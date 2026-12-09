import torch
import random
import numpy as np
import os
import os.path as osp
import time
import datetime
import argparse
import logging
import json
import platform
import inspect
from tqdm import tqdm

import hawp
from hawp.base.utils.comm import to_device
from hawp.base.utils.logger import setup_logger
from hawp.base.utils.metric_logger import MetricLogger
from hawp.base.utils.miscellaneous import save_config
from hawp.base.utils.checkpoint import DetectronCheckpointer
from hawp.base.utils.metric_evaluation import TPFP, AP

from hawp.fsl.dataset import build_train_dataset, build_test_dataset
from hawp.fsl.config import cfg
from hawp.fsl.config.paths_catalog import DatasetCatalog
from hawp.fsl.model.build import build_model
from hawp.fsl.solver import make_lr_scheduler, make_optimizer

AVAILABLE_DATASETS = ('wireframe_test', 'york_test')

def get_output_dir(root, basename):
    timestamp = datetime.datetime.now().strftime('%y%m%d-%H%M%S')
    return os.path.join(root,basename,timestamp)


def get_tensorboard_log_dir(output_dir):
    """Return a Windows-safe TensorBoard directory without changing run outputs."""
    tensorboard_root = os.environ.get('HAWP_TENSORBOARD_ROOT')
    if tensorboard_root:
        variant = os.path.basename(os.path.dirname(output_dir))
        seed = os.path.basename(output_dir)
        return os.path.join(tensorboard_root, variant, seed)
    return os.path.join(output_dir, 'tensorboard_logs')

def compute_sap(result_list, annotations_dict, threshold):
    tp_list, fp_list, scores_list = [],[],[]
    n_gt = 0
    for res in result_list:
        filename = res['filename']
        gt = annotations_dict[filename]
        lines_pred = np.array(res['lines_pred'],dtype=np.float32)
        scores = np.array(res['lines_score'],dtype=np.float32)
        sort_idx = np.argsort(-scores)
        
        lines_pred = lines_pred[sort_idx]
        scores = scores[sort_idx]
        # import pdb; pdb.set_trace()
        lines_pred[:,0] *= 128/float(res['width'])
        lines_pred[:,1] *= 128/float(res['height'])
        lines_pred[:,2] *= 128/float(res['width'])
        lines_pred[:,3] *= 128/float(res['height'])

        lines_gt   = np.array(gt['lines'],dtype=np.float32)
        lines_gt[:,0]  *= 128/float(gt['width'])
        lines_gt[:,1]  *= 128/float(gt['height'])
        lines_gt[:,2]  *= 128/float(gt['width'])
        lines_gt[:,3]  *= 128/float(gt['height'])

        tp, fp = TPFP(lines_pred,lines_gt,threshold)
        
        n_gt += lines_gt.shape[0]
        tp_list.append(tp)
        fp_list.append(fp)
        scores_list.append(scores)

    tp_list = np.concatenate(tp_list)
    fp_list = np.concatenate(fp_list)
    scores_list = np.concatenate(scores_list)
    idx = np.argsort(scores_list)[::-1]
    tp = np.cumsum(tp_list[idx])/n_gt
    fp = np.cumsum(fp_list[idx])/n_gt
    rcs = tp
    pcs = tp/np.maximum(tp+fp,1e-9)
    sAP = AP(tp,fp)*100
    return sAP, pcs, rcs


def validate(cfg, model, val_datasets, device, logger):
    """
    在验证集上评估模型性能

    Args:
        cfg: 配置对象
        model: 模型
        val_datasets: 验证数据集列表
        device: 设备
        logger: 日志记录器

    Returns:
        dict: 验证指标字典 {'sAP5': xx, 'sAP10': xx, 'sAP15': xx}
    """
    model.eval()
    metrics = {}

    for name, dataset in val_datasets:
        logger.info(f'Validating on {name} dataset ({len(dataset)} images)...')
        results = []

        # 运行推理
        with torch.no_grad():
            for images, annotations in tqdm(dataset, desc='Validation'):
                images = images.to(device, non_blocking=True)
                output, extra_info = model(images, annotations=annotations)
                output = to_device(output, 'cpu')

                # 转换为JSON可序列化格式
                for k in output.keys():
                    if isinstance(output[k], torch.Tensor):
                        output[k] = output[k].tolist()
                results.append(output)

        # 加载标注
        ann_file = DatasetCatalog.get(name)['args']['ann_file']
        with open(ann_file, 'r') as f:
            annotations_list = json.load(f)
        annotations_dict = {ann['filename']: ann for ann in annotations_list}

        # 计算sAP指标
        thresholds = [5, 10, 15]
        for threshold in thresholds:
            sAP, pcs, rcs = compute_sap(results, annotations_dict, threshold)
            metric_name = f'{name}_sAP{threshold}'
            metrics[metric_name] = sAP
            logger.info(f'  {metric_name} = {sAP:.2f}%')

    model.train()
    return metrics

class LossReducer:
    """Apply the fixed loss weights of the final training configuration."""

    def __init__(self, cfg, device="cuda"):
        if cfg.MODEL.LOSS_WEIGHTING_METHOD != "fixed":
            raise ValueError("The final JLANet uses fixed loss weights")
        self.loss_weights = dict(cfg.MODEL.LOSS_WEIGHTS)
        self.is_learnable = False

    def __call__(self, loss_dict):
        return sum(self.loss_weights[k] * loss_dict[k] for k in self.loss_weights), {}

def train(cfg, model, train_dataset, val_datasets, optimizer, scheduler, loss_reducer, checkpointer, arguments):
    # Import TensorBoard only in the main training process. On Windows, each
    # spawned DataLoader worker imports this module; a top-level import would
    # load TensorFlow/oneDNN once per worker and waste several GB of RAM.
    from torch.utils.tensorboard import SummaryWriter

    logger = logging.getLogger("hawp.trainer")
    device = cfg.MODEL.DEVICE
    model = model.to(device)
    start_training_time = time.time()
    end = time.time()

    start_epoch = arguments['epoch']
    num_epochs = arguments['max_epoch'] - start_epoch
    epoch_size = len(train_dataset)

    epoch = arguments['epoch'] +1

    total_iterations = num_epochs*epoch_size
    step = 0
    # experiment.clean()

    # TensorFlow gfile (used by TensorBoard when TensorFlow is installed) can
    # reject valid Windows paths containing CJK characters. The Windows runner
    # supplies an ASCII-only root; Linux and other runs retain the local path.
    log_dir = get_tensorboard_log_dir(cfg.OUTPUT_DIR)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)
    to_device_supports_non_blocking = (
        'non_blocking' in inspect.signature(to_device).parameters
    )

    # 验证集监控相关变量
    val_interval = cfg.get('VAL_INTERVAL', 5)  # 默认每5个epoch验证一次
    best_sAP = 0.0
    best_epoch = 0
    
    for epoch in range(start_epoch+1, start_epoch+num_epochs+1):
        model.train()            
        loss_meters = MetricLogger(" ")
        aux_meters = MetricLogger(" ")
        sys_meters = MetricLogger(" ")
        # for it, (images, targets, metas) in enumerate(train_dataset):
        for it, (images, annotations) in enumerate(train_dataset):
            data_time = time.time() - end
            images = images.to(device, non_blocking=True)
            if to_device_supports_non_blocking:
                annotations = to_device(annotations, device, non_blocking=True)
            else:
                annotations = to_device(annotations, device)

            loss_dict, extra_info = model(images,annotations)
            total_loss, weights_dict = loss_reducer(loss_dict)

            with torch.no_grad():
                # Disabled/empty loss branches may legitimately return a
                # Python numeric zero. Accept both tensors and numeric scalars
                # when preparing metrics; this does not alter total_loss or
                # the backward graph.
                loss_dict_reduced = {
                    k: v.item() if torch.is_tensor(v) else float(v)
                    for k, v in loss_dict.items()
                }
                loss_reduced = total_loss.item()
                loss_meters.update(loss=loss_reduced, **loss_dict_reduced)
                aux_meters.update(**extra_info)

                # Log dynamic weights if available
                if weights_dict:
                    aux_meters.update(**weights_dict)

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            batch_time = time.time() - end
            end = time.time()
            sys_meters.update(time=batch_time, data=data_time)

            total_iterations -= 1
            step +=1
            
            eta_seconds = sys_meters.time.global_avg*total_iterations
            eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))

            if it % 20 == 0 or it+1 == len(train_dataset):
                logger.info(
                    "".join(
                        [
                            "eta: {eta} ",
                            "epoch: {epoch} ",
                            "iter: {iter} ",
                            "lr: {lr:.6f} ",
                            "max mem: {memory:.0f}\n",
                            "RUNTIME: {sys_meters}\n",
                            "LOSSES: {loss_meters}\n",
                            "AUXINFO: {aux_meters}\n"
                            "WorkingDIR: {wdir}\n"
                        ]
                    ).format(
                        eta=eta_string,
                        epoch=epoch,
                        iter=it,
                        loss_meters=str(loss_meters),
                        sys_meters=str(sys_meters),
                        aux_meters=str(aux_meters),
                        lr=optimizer.param_groups[0]["lr"],
                        memory=torch.cuda.max_memory_allocated() / 1024.0 / 1024.0,
                        wdir = cfg.OUTPUT_DIR
                    )
                )

            writer.add_scalar("loss", loss_reduced, step)

        scheduler.step()

        # 验证集评估
        if val_datasets is not None and epoch % val_interval == 0:
            logger.info(f"\n{'='*60}")
            logger.info(f"Running validation at epoch {epoch}")
            logger.info(f"{'='*60}")

            val_metrics = validate(cfg, model, val_datasets, device, logger)

            # 记录验证指标到tensorboard
            for metric_name, metric_value in val_metrics.items():
                writer.add_scalar(f'validation/{metric_name}', metric_value, epoch)

            # 使用sAP10作为主要指标
            main_metric_name = list(val_metrics.keys())[1]  # 通常是 sAP10
            current_sAP = val_metrics[main_metric_name]

            # 保存最佳模型
            if current_sAP > best_sAP:
                best_sAP = current_sAP
                best_epoch = epoch
                logger.info(f"New best model: {main_metric_name} = {best_sAP:.2f}% at epoch {epoch}")
                checkpointer.save('model_best', epoch=epoch)

            logger.info(f"Best {main_metric_name} = {best_sAP:.2f}% (epoch {best_epoch})")
            logger.info(f"{'='*60}\n")

        checkpointer.save('model_{:05d}'.format(epoch), epoch=epoch)
                
    writer.close()
    total_training_time = time.time() - start_training_time
    total_time_str = str(datetime.timedelta(seconds=total_training_time))

    logger.info(
        "Total training time: {} ({:.4f} s / epoch)".format(
            total_time_str, total_training_time / (max_epoch)
        )
    )

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description='HAWPv2 Training')

    parser.add_argument("config",
                        # metavar="FILE",
                        help="path to config file",
                        type=str,
                        )

    parser.add_argument('--logdir',required=True, type=str)
    parser.add_argument('--run-dir', default=None, type=str,
                        help='Exact output directory for scripted runs; bypasses timestamp naming')
    parser.add_argument('--resume',default=None, type=str)
    parser.add_argument("--clean",
                        default=False,
                        action='store_true')
    parser.add_argument("--seed",
                        default=42,
                        type=int)
    
    parser.add_argument('--tf32', default=False, action='store_true', help='toggle on the TF32 of pytorch')
    parser.add_argument('--dtm', default=True, choices=[True, False], help='toggle the deterministic option of CUDNN. This option will affect the replication of experiments')

    args = parser.parse_args()
    torch.backends.cudnn.allow_tf32 = args.tf32
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.deterministic = args.dtm

    assert args.config.endswith('yaml') or args.config.endswith('yml')
    config_basename = os.path.basename(args.config)
    if config_basename.endswith('yaml'):
        config_basename = config_basename[:-5]
    else:
        config_basename = config_basename[:-4]

    cfg.merge_from_file(args.config)

    output_dir = os.path.abspath(args.run_dir) if args.run_dir else get_output_dir(args.logdir,config_basename)
    cfg.OUTPUT_DIR = output_dir
    if os.path.exists(output_dir) and not args.resume:
        raise FileExistsError(
            f"Output directory already exists: {output_dir}. Use a new run ID or --resume; "
            "the trainer will not overwrite an existing run."
        )
    os.makedirs(output_dir, exist_ok=bool(args.resume))
    

    logger = setup_logger('hawp', output_dir, out_file='train.log')

    logger.info(args)
    logger.info("Loaded configuration file {}".format(args.config))

    with open(args.config,"r") as cf:
        config_str = "\n" + cf.read()
        logger.info(config_str)

    logger.info("Running with config:\n{}".format(cfg))
    output_config_path = os.path.join(output_dir, 'config.yaml')
    logger.info("Saving config into: {}".format(output_config_path))
    save_config(cfg, output_config_path)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    # Older frozen Ubuntu configurations predate the explicit I/O-profile
    # fields. Keep resume backward compatible without changing their loader
    # behavior; these fallbacks describe that already-running legacy profile.
    train_num_workers = cfg.DATALOADER.NUM_WORKERS
    metadata = {
        'seed': args.seed,
        'config_source': os.path.abspath(args.config),
        'output_dir': output_dir,
        'python': platform.python_version(),
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'tf32': args.tf32,
        'deterministic_cudnn': args.dtm,
        'runtime_protocol': getattr(cfg.DATALOADER, 'RUNTIME_PROFILE', 'ubuntu_io_v1_legacy'),
        'tensorboard_log_dir': get_tensorboard_log_dir(output_dir),
        'dataloader': {
            'num_workers': cfg.DATALOADER.NUM_WORKERS,
            'test_num_workers': getattr(cfg.DATALOADER, 'TEST_NUM_WORKERS', train_num_workers),
            'persistent_workers': getattr(cfg.DATALOADER, 'PERSISTENT_WORKERS', False),
            'pin_memory': getattr(cfg.DATALOADER, 'PIN_MEMORY', False),
            'prefetch_factor': getattr(cfg.DATALOADER, 'PREFETCH_FACTOR', 2),
        },
    }
    with open(os.path.join(output_dir, 'run_metadata.json'), 'w', encoding='utf-8') as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    model = build_model(cfg)
    device = cfg.MODEL.DEVICE

    # Create loss reducer (may contain learnable parameters)
    loss_reducer = LossReducer(cfg, device=device)

    # Create optimizer (include loss reducer parameters if learnable)
    optimizer = make_optimizer(cfg, model)

    scheduler = make_lr_scheduler(cfg, optimizer)

    arguments = {}
    arguments["epoch"] = 0
    max_epoch = cfg.SOLVER.MAX_EPOCH
    arguments["max_epoch"] = max_epoch

    # Checkpointer (include loss_reducer if learnable)
    save_dict = {'model': model, 'optimizer': optimizer, 'scheduler': scheduler}

    checkpointer = DetectronCheckpointer(cfg,
                                         model,
                                         optimizer,
                                         scheduler=scheduler,
                                         save_dir=cfg.OUTPUT_DIR,
                                         save_to_disk=True,
                                         logger=logger)
    if args.resume:
        state_dict = torch.load(args.resume, map_location='cpu')
        model.load_state_dict(state_dict['model'],strict=False)
        logger.info('loading the pretrained model from {}'.format(args.resume))
        
        # Load optimizer state
        if 'optimizer' in state_dict and optimizer is not None:
            optimizer.load_state_dict(state_dict['optimizer'])
            # Model parameters are moved to CUDA when train() starts, whereas
            # torch.load(..., map_location='cpu') leaves Adam/AMSGrad buffers
            # on CPU. Move the floating optimizer buffers now, but retain the
            # scalar ``step`` tensor on CPU for non-capturable Adam.
            for optimizer_state in optimizer.state.values():
                for key, value in optimizer_state.items():
                    if torch.is_tensor(value) and key != 'step':
                        optimizer_state[key] = value.to(device)
            logger.info('loading optimizer state from checkpoint')
        
        # Load scheduler state
        if 'scheduler' in state_dict and scheduler is not None:
            scheduler.load_state_dict(state_dict['scheduler'])
            logger.info('loading scheduler state from checkpoint')
        
        # Load epoch number
        if 'epoch' in state_dict:
            arguments['epoch'] = state_dict['epoch']
            logger.info(f'resuming from epoch {arguments["epoch"]}')

        # Load loss_reducer state if available
        if loss_reducer.is_learnable and 'loss_reducer' in state_dict:
            loss_reducer.loss_weighter.load_state_dict(state_dict['loss_reducer'])
            logger.info('loading the loss weighter state from checkpoint')
        
    train_dataset = build_train_dataset(cfg)
    logger.info('Train dataset size = {}'.format(len(train_dataset)))

    # 构建验证数据集
    val_datasets = None
    if len(cfg.DATASETS.VAL) > 0:
        logger.info('Building validation datasets...')
        val_datasets = build_test_dataset(cfg, dataset_list=cfg.DATASETS.VAL)
        for name, dataset in val_datasets:
            logger.info(f'  Validation dataset: {name}, size = {len(dataset)}')

    train(cfg, model, train_dataset, val_datasets, optimizer, scheduler, loss_reducer, checkpointer, arguments)    



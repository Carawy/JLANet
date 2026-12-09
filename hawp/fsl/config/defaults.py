from yacs.config import CfgNode as CN
from .models import MODELS
from .dataset import DATASETS
from .solver import SOLVER
cfg = CN()

cfg.ENCODER = CN()
cfg.ENCODER.DIS_TH = 5
cfg.ENCODER.ANG_TH = 0.1
cfg.ENCODER.NUM_STATIC_POS_LINES = 300
cfg.ENCODER.NUM_STATIC_NEG_LINES = 40
cfg.ENCODER.BACKGROUND_WEIGHT = 0.0
cfg.MODELING_PATH = 'hawp'
cfg.MODEL = MODELS
cfg.DATASETS = DATASETS
cfg.SOLVER = SOLVER

cfg.DATALOADER = CN()
cfg.DATALOADER.NUM_WORKERS = 8
cfg.DATALOADER.TEST_NUM_WORKERS = 2
cfg.DATALOADER.PERSISTENT_WORKERS = False
cfg.DATALOADER.PIN_MEMORY = False
cfg.DATALOADER.PREFETCH_FACTOR = 2
cfg.DATALOADER.RUNTIME_PROFILE = "legacy"
cfg.OUTPUT_DIR = "outputs/dev"

# Validation settings
cfg.VAL_INTERVAL = 5  # Evaluate on validation set every N epochs

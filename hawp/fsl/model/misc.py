import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

def non_maximum_suppression(a):
    ap = F.max_pool2d(a, 3, stride=1, padding=1)
    mask = (a == ap).float().clamp(min=0.0)

    return a * mask

def post_jheatmap_torch(jloc, joff=None, topk=1000, threshold=1e-2):
    """
    ONNX/TensorRT 兼容的 junction post-processing (纯 PyTorch 实现)

    Args:
        jloc: [H, W] heatmap (torch.Tensor, GPU)
        joff: [2, H, W] offset (torch.Tensor, GPU, optional)
        topk: 最多保留多少个 junction
        threshold: 置信度阈值

    Returns:
        junctions: [N, 2] tensor (x, y)
        scores: [N] tensor (confidence)
    """
    device = jloc.device
    H, W = jloc.shape

    # 1. MaxPool NMS (ONNX/TensorRT 原生支持)
    jloc_nms = non_maximum_suppression(jloc[None, None])[0, 0]

    # 2. 降低非极大值点的权重 (模拟原版的 *0.6 操作)
    # 这里简化处理,直接用 NMS 后的结果

    # 3. TopK (ONNX/TensorRT 原生支持)
    jloc_flat = jloc_nms.flatten()
    topk_actual = min(topk, jloc_flat.numel())
    scores, indices = torch.topk(jloc_flat, k=topk_actual)

    # 4. Threshold 过滤 (ONNX/TensorRT 原生支持)
    keep_mask = scores >= threshold

    if keep_mask.sum() == 0:
        # 没有满足阈值的点,返回空结果
        return torch.zeros((0, 2), device=device), torch.zeros(0, device=device)

    scores = scores[keep_mask]
    indices = indices[keep_mask]

    # 5. 索引转坐标 (ONNX/TensorRT 原生支持)
    y = torch.div(indices, W, rounding_mode='floor').float()
    x = (indices % W).float()

    # 6. Offset 修正 (可选, ONNX/TensorRT 原生支持)
    if joff is not None:
        y_indices = torch.div(indices, W, rounding_mode='floor')
        x_indices = indices % W
        x += joff[0, y_indices, x_indices]
        y += joff[1, y_indices, x_indices]

    # 7. +0.5 像素对齐
    x += 0.5
    y += 0.5

    # 8. 拼接结果 [N, 2] (x, y)
    junctions = torch.stack([x, y], dim=1)

    return junctions, scores

def get_junctions(jloc, joff, topk = 300, th=0):
    height, width = jloc.size(1), jloc.size(2)
    jloc = jloc.reshape(-1)
    joff = joff.reshape(2, -1)

    
    scores, index = torch.topk(jloc, k=topk)
    # y = (index // width).float() + torch.gather(joff[1], 0, index) + 0.5
    y = torch.div(index,width,rounding_mode='trunc').float()+ torch.gather(joff[1], 0, index) + 0.5
    x = (index % width).float() + torch.gather(joff[0], 0, index) + 0.5

    junctions = torch.stack((x, y)).t()

    return junctions[scores>th], scores[scores>th]

def plot_lines(lines, scale=1.0, color = 'red', **kwargs):
    if isinstance(lines, np.ndarray):
        plt.plot([lines[:,0]*scale,lines[:,2]*scale],[lines[:,1]*scale,lines[:,3]*scale],color=color,linestyle='-')
    else:
        lines_np = lines.detach().cpu().numpy()
        plt.plot([lines_np[:,0]*scale,lines_np[:,2]*scale],[lines_np[:,1]*scale,lines_np[:,3]*scale],color=color,linestyle='-')

    
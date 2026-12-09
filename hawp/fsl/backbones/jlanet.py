"""Canonical JLANet backbone used by the final PointLine configuration.

Historical prototype modules were removed after dependency and checkpoint audits.
"""

from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

__all__ = ["PointLineNet", "EfficientUNet", "JLCrossAttentionGate"]

def simple_nms(scores, nms_radius: int):
    """ Fast Non-maximum suppression to remove nearby points """
    assert(nms_radius >= 0)

    def max_pool(x):
        return torch.nn.functional.max_pool2d(
            x, kernel_size=nms_radius*2+1, stride=1, padding=nms_radius)

    zeros = torch.zeros_like(scores)
    max_mask = scores == max_pool(scores)
    for _ in range(2):
        supp_mask = max_pool(max_mask.float()) > 0
        supp_scores = torch.where(supp_mask, zeros, scores)
        new_max_mask = supp_scores == max_pool(supp_scores)
        max_mask = max_mask | (new_max_mask & (~supp_mask))
    return torch.where(max_mask, scores, zeros)


def remove_borders(keypoints, scores, border: int, height: int, width: int):
    """ Removes keypoints too close to the border """
    mask_h = (keypoints[:, 0] >= border) & (keypoints[:, 0] < (height - border))
    mask_w = (keypoints[:, 1] >= border) & (keypoints[:, 1] < (width - border))
    mask = mask_h & mask_w
    return keypoints[mask], scores[mask]


def top_k_keypoints(keypoints, scores, k: int):
    if k >= len(keypoints):
        return keypoints, scores
    scores, indices = torch.topk(scores, k, dim=0)
    return keypoints[indices], scores


def sample_descriptors(keypoints, descriptors, s: int = 8):
    """ Interpolate descriptors at keypoint locations """
    b, c, h, w = descriptors.shape
    keypoints = keypoints - s / 2 + 0.5
    keypoints /= torch.tensor([(w*s - s/2 - 0.5), (h*s - s/2 - 0.5)],
                              ).to(keypoints)[None]
    keypoints = keypoints*2 - 1  # normalize to (-1, 1)
    args = {'align_corners': True} if torch.__version__ >= '1.3' else {}
    descriptors = torch.nn.functional.grid_sample(
        descriptors, keypoints.view(b, 1, -1, 2), mode='bilinear', **args)
    descriptors = torch.nn.functional.normalize(
        descriptors.reshape(b, c, -1), p=2, dim=1)
    return descriptors


class SuperPoint(nn.Module):
    """SuperPoint Convolutional Detector and Descriptor

    SuperPoint: Self-Supervised Interest Point Detection and
    Description. Daniel DeTone, Tomasz Malisiewicz, and Andrew
    Rabinovich. In CVPRW, 2019. https://arxiv.org/abs/1712.07629

    """
    default_config = {
        'descriptor_dim': 256,
        'nms_radius': 4,
        'keypoint_threshold': 0.005,
        'max_keypoints': -1,
        'remove_borders': 4,
    }

    def __init__(self, config):
        super().__init__()
        self.config = {**self.default_config, **config}

        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        c1, c2, c3, c4, c5 = 64, 64, 128, 128, 256

        self.conv1a = nn.Conv2d(1, c1, kernel_size=3, stride=1, padding=1)
        self.conv1b = nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1)
        self.conv2a = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1)
        self.conv2b = nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1)
        self.conv3a = nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1)
        self.conv3b = nn.Conv2d(c3, c3, kernel_size=3, stride=1, padding=1)
        self.conv4a = nn.Conv2d(c3, c4, kernel_size=3, stride=1, padding=1)
        self.conv4b = nn.Conv2d(c4, c4, kernel_size=3, stride=1, padding=1)

        self.convPa = nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.convPb = nn.Conv2d(c5, 65, kernel_size=1, stride=1, padding=0)

        self.convDa = nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.convDb = nn.Conv2d(
            c5, self.config['descriptor_dim'],
            kernel_size=1, stride=1, padding=0)

        path = Path(__file__).parent.parent / 'point_model/point_model.pth'
        self.load_state_dict(torch.load(str(path), map_location="cpu", weights_only=True))

        mk = self.config['max_keypoints']
        if mk == 0 or mk < -1:
            raise ValueError('\"max_keypoints\" must be positive or \"-1\"')

        print('Loaded SuperPoint model')

    def forward(self, data):
        """ Compute keypoints, scores, descriptors for image """
        # Shared Encoder
        features = []
        x = self.relu(self.conv1a(data))
        x = self.relu(self.conv1b(x))
        features.append(x)                  # [B, 64, H, W]
        x = self.pool(x)
        x = self.relu(self.conv2a(x))
        x = self.relu(self.conv2b(x))
        features.append(x)                  # [B, 64, H/2, W/2]
        x = self.pool(x)
        x = self.relu(self.conv3a(x))
        x = self.relu(self.conv3b(x))
        features.append(x)                  # [B, 128, H/4, W/4]

        x = self.pool(x)
        x = self.relu(self.conv4a(x))
        x = self.relu(self.conv4b(x))

        # Compute the dense keypoint scores
        cPa = self.relu(self.convPa(x))
        scores = self.convPb(cPa)
        scores = torch.nn.functional.softmax(scores, 1)[:, :-1]
        b, _, h, w = scores.shape
        scores = scores.permute(0, 2, 3, 1).reshape(b, h, w, 8, 8)
        scores = scores.permute(0, 1, 3, 2, 4).reshape(b, h*8, w*8)
        scores = simple_nms(scores, self.config['nms_radius'])

        # Extract keypoints
        keypoints = [
            torch.nonzero(s > self.config['keypoint_threshold'])
            for s in scores]
        scores = [s[tuple(k.t())] for s, k in zip(scores, keypoints)]

        # Discard keypoints near the image borders
        keypoints, scores = list(zip(*[
            remove_borders(k, s, self.config['remove_borders'], h*8, w*8)
            for k, s in zip(keypoints, scores)]))

        # Keep the k keypoints with highest score
        if self.config['max_keypoints'] >= 0:
            keypoints, scores = list(zip(*[
                top_k_keypoints(k, s, self.config['max_keypoints'])
                for k, s in zip(keypoints, scores)]))

        # Convert (h, w) to (x, y)
        keypoints = [torch.flip(k, [1]).float() for k in keypoints]

        # Compute the dense descriptors
        cDa = self.relu(self.convDa(x))
        descriptors = self.convDb(cDa)
        descriptors = torch.nn.functional.normalize(descriptors, p=2, dim=1)

        # Extract descriptors
        descriptors = [sample_descriptors(k[None], d[None], 8)[0]
                       for k, d in zip(keypoints, descriptors)]

        return {
            'features': features,
            'keypoints': keypoints,
            'scores': scores,
            'descriptors': descriptors,
        }


class StripPooling(nn.Module):
    """Strip Pooling Attention for Line Detection (标准论文版本)
    
    论文: Strip Pooling: Rethinking Spatial Pooling for Scene Parsing (CVPR 2020)
    链接: https://arxiv.org/abs/2003.13328
    
    标准实现流程:
    1. 水平池化 (H, W) -> (H, 1) -> 卷积变换 -> (H, 1)
    2. 垂直池化 (H, W) -> (1, W) -> 卷积变换 -> (1, W)
    3. **融合**: 两个分支广播相加 -> (H, W)
    4. **1×1 卷积融合** (这一步之前漏了！) -> (H, W)
    5. Sigmoid -> 注意力图
    6. 与输入相乘
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        
        inter_channels = channels // reduction
        
        # 水平条带池化分支（捕捉垂直方向的线段）
        self.horizontal_pool = nn.AdaptiveAvgPool2d((None, 1))  # (H, W) -> (H, 1)
        self.horizontal_conv = nn.Sequential(
            nn.Conv2d(channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True)
        )
        
        # 垂直条带池化分支（捕捉水平方向的线段）
        self.vertical_pool = nn.AdaptiveAvgPool2d((1, None))  # (H, W) -> (1, W)
        self.vertical_conv = nn.Sequential(
            nn.Conv2d(channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True)
        )
        
        # ⭐ 关键：融合卷积（将两个方向的特征融合）
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(inter_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        
        Returns:
            out: (B, C, H, W) - Strip Pooling 增强的特征
        """
        B, C, H, W = x.size()
        
        # 水平条带: 每一行做平均池化 -> (B, C, H, 1)
        h_pool = self.horizontal_pool(x)  # (B, C, H, 1)
        h_feat = self.horizontal_conv(h_pool)  # (B, C//r, H, 1)
        
        # 垂直条带: 每一列做平均池化 -> (B, C, 1, W)
        v_pool = self.vertical_pool(x)  # (B, C, 1, W)
        v_feat = self.vertical_conv(v_pool)  # (B, C//r, 1, W)
        
        # 两个方向广播相加: (B, C//r, H, 1) + (B, C//r, 1, W) -> (B, C//r, H, W)
        fused_feat = h_feat + v_feat
        
        # ⭐ 融合卷积: (B, C//r, H, W) -> (B, C, H, W)
        fused_feat = self.fusion_conv(fused_feat)
        
        # Sigmoid 生成注意力图
        strip_att = self.sigmoid(fused_feat)

        # 与输入相乘并添加残差连接（论文标准实现）⭐
        return x * strip_att + x


class JLResBlock(nn.Module):
      def __init__(self, in_channels, out_channels=None, reduction=16, use_se=True):
          super().__init__()

          # 默认输出通道等于输入通道
          if out_channels is None:
              out_channels = in_channels

          self.in_channels = in_channels
          self.out_channels = out_channels

          # 第一层卷积：处理通道变化（in_channels → out_channels）
          self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, stride=1, bias=False)
          self.bn1 = nn.BatchNorm2d(out_channels)

          # 第二层卷积：保持通道不变（out_channels → out_channels）
          self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, stride=1, bias=False)
          self.bn2 = nn.BatchNorm2d(out_channels)

          # Shortcut 投影：当输入输出通道不同时，需要投影
          if in_channels != out_channels:
              self.shortcut = nn.Sequential(
                  nn.Conv2d(in_channels, out_channels, 1, bias=False),
                  nn.BatchNorm2d(out_channels)
              )
          else:
              self.shortcut = None

          # 轻量级 SE 通道注意力（可选）
          # 参数量: out_channels * (out_channels/reduction) * 2 ≈ 1K (对于 128 通道)
          if use_se:
              self.se = nn.Sequential(
                  nn.AdaptiveAvgPool2d(1),  # Global average pooling
                  nn.Conv2d(out_channels, out_channels // reduction, 1, bias=False),
                  nn.ReLU(inplace=True),
                  nn.Conv2d(out_channels // reduction, out_channels, 1, bias=False),
                  nn.Sigmoid()
              )
          else:
              self.se = None

          self.relu = nn.ReLU(inplace=True)

      def forward(self, x):
          # Shortcut: 如果通道不同，需要投影
          if self.shortcut is not None:
              identity = self.shortcut(x)
          else:
              identity = x

          # 第一层卷积（处理通道变化）
          out = self.conv1(x)
          out = self.bn1(out)
          out = self.relu(out)

          # 第二层卷积（无激活）
          out = self.conv2(out)
          out = self.bn2(out)

          # SE 通道注意力（可选，轻量级）
          if self.se is not None:
              se_weight = self.se(out)  # (B, C_out, 1, 1)
              out = out * se_weight     # Channel-wise reweighting

          out = out + identity
          out = self.relu(out)

          return out


def build_skip_gate(gate_type, channels, junction_branch="conv3x3", line_branch="conv7x7", jl_reduction=4):
    gate_type = str(gate_type).lower()
    if gate_type == "se":
        return SEAttentionGate(channels)
    if gate_type == "jla":
        return JLCrossAttentionGate(
            channels,
            jl_reduction=jl_reduction,
            junction_branch=junction_branch,
            line_branch=line_branch,
        )
    raise ValueError(
        f"Unknown gate type {gate_type!r}; expected se or jla"
    )


class EfficientUNet(nn.Module):

    def __init__(self, input_channel, conv_channel, output_channel, layer_num=5,
                 use_skip_attention=True, use_deep_supervision=False,
                 use_aspp=True, use_boundary_enhancement=True,
                 use_strip_pooling=True, use_cbam=True,
                 gate_layout=("se", "jla", "jla"),
                 junction_branch="conv3x3", line_branch="conv7x7",
                 jl_reduction=4):
        """
        Args:
            input_channel: 输入通道数
            conv_channel: 卷积通道数 (D0)
            output_channel: 输出通道数
            layer_num: UNet层数 (默认5)
            use_skip_attention: 是否使用skip attention (默认True)
            use_deep_supervision: 是否使用深度监督 (默认False)
            use_aspp: 是否在Layer 5使用ASPP (默认True)
            use_boundary_enhancement: 是否使用边界增强 (默认True)
        """
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU(inplace=True)
        self.use_skip_attention = use_skip_attention
        if use_deep_supervision:
            raise ValueError("The final JLANet does not use deep supervision")
        self.use_deep_supervision = False
        self.use_aspp = use_aspp
        self.use_boundary_enhancement = use_boundary_enhancement
        self.use_strip_pooling = use_strip_pooling
        self.use_cbam = use_cbam
        self.gate_layout = tuple(str(value).lower() for value in gate_layout)
        if len(self.gate_layout) != 3:
            raise ValueError("gate_layout must contain [low, middle, high] gate names")

        # 采用原版 UNet 通道设计：编码器 D0，解码器 D1
        D0 = conv_channel        # 编码器通道 (128)
        D1 = conv_channel // 2   # 解码器通道 (64)

        # ==================== 编码器 ====================

        def strip_pooling():
            return StripPooling(D0, reduction=8) if use_strip_pooling else nn.Identity()

        self.conv1 = nn.Sequential(
            JLResBlock(input_channel,D0, use_se=False),
            strip_pooling()
        )

        # 层2 (64x64): 标准残差块（无注意力）
        # Layer 2-4: 每层改为 2 个残差块
        self.conv2 = nn.Sequential(
            JLResBlock(D0, use_se=False),
            strip_pooling()
        )

        self.conv3 = nn.Sequential(
            JLResBlock(D0, use_se=False),
            JLResBlock(D0, use_se=False)
        )


        self.conv4 = nn.Sequential(
            JLResBlock(D0, use_se=False),
            JLResBlock(D0, use_se=False)
        )

        if use_aspp or use_cbam:
            self.layer5_expand = nn.Conv2d(D0, 2*D0, kernel_size=1)  # 先扩展通道
            self.bn5_expand = nn.BatchNorm2d(2*D0)
            self.layer5_reduce = nn.Conv2d(2*D0, D0, kernel_size=1)  # 再降回D0
            self.bn5_reduce = nn.BatchNorm2d(D0)
        if use_aspp:
            # 使用ASPP捕捉多尺度上下文
            self.aspp = ASPP(in_channels=2*D0, out_channels=2*D0)
        if use_cbam:
            self.bottleneck_cbam = CBAM(2*D0, reduction=8, kernel_size=7)


        # 上采样 + 融合层3 (32x32)
        # 使用双线性插值
        if use_skip_attention:
            self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
            self.up3_conv = nn.Conv2d(D0, D0, kernel_size=3, padding=1, bias=False)
            self.bn_up3_conv = nn.BatchNorm2d(D0)
            self.skip3_att = build_skip_gate(
                self.gate_layout[0], D0, junction_branch, line_branch, jl_reduction
            )
            self.fusion3 = nn.Conv2d(2*D0, D0, kernel_size=1, bias=False)
            self.bn_fusion3 = nn.BatchNorm2d(D0)
            self.dec3 = nn.Sequential(
            JLResBlock(D0, use_se=False),
            JLResBlock(D0, use_se=False)
        )

        # 上采样 + 融合层2 (64x64)
        # 使用双线性插值
        if use_skip_attention:
            self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
            self.up2_conv = nn.Conv2d(D0, D0, kernel_size=3, padding=1, bias=False)
            self.bn_up2_conv = nn.BatchNorm2d(D0)
            self.skip2_att = build_skip_gate(
                self.gate_layout[1], D0, junction_branch, line_branch, jl_reduction
            )
            self.fusion2 = nn.Conv2d(2*D0, D0, kernel_size=1, bias=False)
            self.bn_fusion2 = nn.BatchNorm2d(D0)
            self.dec2 = nn.Sequential(
            JLResBlock(D0, use_se=False),
            strip_pooling()
        )


        # 上采样 + 融合层1 (128x128)
        # 使用双线性插值
        if use_skip_attention:
            self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
            self.up1_conv = nn.Conv2d(D0, D0, kernel_size=3, padding=1, bias=False)
            self.bn_up1_conv = nn.BatchNorm2d(D0)
            self.skip1_att = build_skip_gate(
                self.gate_layout[2], D0, junction_branch, line_branch, jl_reduction
            )
            self.fusion1 = nn.Conv2d(2*D0, D0, kernel_size=1, bias=False)
            self.bn_fusion1 = nn.BatchNorm2d(D0)
            self.dec1 = nn.Sequential(
            JLResBlock(D0, use_se=False),
            strip_pooling()
        )


        # Dropout for decoder regularization (prevent overfitting)
        # Disabled for single stack baseline (test if dropout is needed)
        self.dropout_dec3 = nn.Dropout2d(0.0)   # Layer 3 (32×32): disabled
        self.dropout_dec2 = nn.Dropout2d(0.0)   # Layer 2 (64×64): disabled
        self.dropout_dec1 = nn.Dropout2d(0.0)   # Layer 1 (128×128): disabled

        # === Boundary Enhancement（边界增强） ===
        # 只在高分辨率层添加边界增强（128×128和64×64）
        # 原因：线段检测需要1-2像素精度，低分辨率层（32×32、16×16）无法表达精细边界
        # 节省参数：移除2层可减少约0.39M参数，无性能损失
        if use_boundary_enhancement:
            self.boundary_enhance1 = BoundaryEnhancement(D0)  # Layer 1 (128×128) - 4×4像素/特征
            self.boundary_enhance2 = BoundaryEnhancement(D0)  # Layer 2 (64×64) - 8×8像素/特征
            # Layer 3 (32×32)和Layer 4 (16×16)分辨率过低，边界增强无效，已移除

        # 辅助输出头，为每个decoder层提供中间监督信号
        # 16×16瓶颈架构：只有3层解码器（dec3, dec2, dec1）

    def forward(self, x, return_aux=False):
        """Return the final decoder feature tensor."""
        # ==================== 编码器 ====================

        # 层1 (128x128)
        x1 = self.conv1(x)

        # 层2 (64x64)
        x2 = self.pool(x1)
        x2 = self.conv2(x2)  # [B, D0, 64, 64] 

        # 层3 (32x32)
        x3 = self.pool(x2)
        x3 = self.conv3(x3)  # [B, D0, 32, 32] 

        # 层4 (16x16)
        x4 = self.pool(x3)

        if self.use_aspp or self.use_cbam:
            x4 = self.relu(self.bn5_expand(self.layer5_expand(x4)))  # [B, 2*D0, 8, 8] - 扩展通道
        if self.use_aspp:
            # ASPP分支：多尺度上下文聚合
            x4 = self.aspp(x4)  # [B, 2*D0, 8, 8] - ASPP多尺度特征
        if self.use_cbam:
            x4 = self.bottleneck_cbam(x4)  # [B, 2*D0, 8, 8] - CBAM注意力
        if self.use_aspp or self.use_cbam:
            x4 = self.relu(self.bn5_reduce(self.layer5_reduce(x4)))  # [B, D0, 8, 8]
        # else:
        #     x4 = self.relu(self.bn5_expand(self.layer5_expand(x4)))  # [B, 2*D0, 8, 8] - 扩展通道
        #     x4 = self.bottleneck(x4)
        #     x4 = self.relu(self.bn5_reduce(self.layer5_reduce(x4)))  # [B, D0, 8, 8] - 降维

        # ==================== 解码器 ====================
        # 使用双线性插值上采样（零参数，稳定，无伪影）


        d3 = self.up3(x4)  # [B, D0, 32, 32] 
        # d3 = self.relu(self.bn_up3_conv(self.up3_conv(d3)))  # [B, D0, 32, 32]
        d3 = self.dropout_dec3(d3)  # Dropout for regularization

        if self.use_skip_attention:
            skip_gated = self.skip3_att(x3, d3)  # [B, D0, 32, 32]
            merged = torch.cat([d3, skip_gated], dim=1)  # [B, 2*D0, 32, 32]
            d3 = self.relu(self.bn_fusion3(self.fusion3(merged)))  # [B, D0, 32, 32] - 1×1融合
            d3 = self.dec3(d3)  # [B, D0, 32, 32]
        else:
            # 传统模式: skip projection + concat + 融合到 D0
            skip3 = self.relu(self.bn_skip3(self.skip3(x3)))  # [B, D1, 32, 32]
            d3 = torch.cat([d3, skip3], dim=1)  # [B, D1+D1, 32, 32]
            d3 = self.relu(self.bn_merge3(self.merge3(d3)))  # [B, D0, 32, 32]
            d3 = self.dec3(d3)  # [B, D0, 32, 32]

        # Layer 3 (32×32)：分辨率过低，不使用边界增强
        # 单个特征对应原图16×16像素区域，收益极低

        # 上采样 + 融合层2 (64x64)
        d2 = self.up2(d3)  # [B, D0, 64, 64] 
        # d2 = self.relu(self.bn_up2_conv(self.up2_conv(d2)))  # [B, D0, 64, 64]
        d2 = self.dropout_dec2(d2)  # Dropout for regularization

        if self.use_skip_attention:
            skip_gated = self.skip2_att(x2, d2)  # [B, D0, 64, 64]
            merged = torch.cat([d2, skip_gated], dim=1)  # [B, 2*D0, 64, 64]
            d2 = self.relu(self.bn_fusion2(self.fusion2(merged)))  # [B, D0, 64, 64] - 1×1融合
            if self.use_boundary_enhancement:
                d2 = self.boundary_enhance2(d2)  # [B, D0, 64, 64] - 1-2像素级边界refinement
            d2 = self.dec2(d2)  # [B, D0, 64, 64]
        else:
            # 传统模式: skip projection + concat + 融合到 D0
            skip2 = self.relu(self.bn_skip2(self.skip2(x2)))  # [B, D1, 64, 64]
            d2 = torch.cat([d2, skip2], dim=1)  # [B, D1+D1, 64, 64]
            d2 = self.relu(self.bn_merge2(self.merge2(d2)))  # [B, D0, 64, 64]
            d2 = self.dec2(d2)  # [B, D0, 64, 64]


        # 上采样 + 融合层1 (128x128)
        d1 = self.up1(d2)  # [B, D0, 128, 128] 
        # d1 = self.relu(self.bn_up1_conv(self.up1_conv(d1)))  # [B, D0, 128, 128]
        d1 = self.dropout_dec1(d1)  # Dropout for regularization

        if self.use_skip_attention:
            skip_gated = self.skip1_att(x1, d1)  # [B, D0, 128, 128]
            merged = torch.cat([d1, skip_gated], dim=1)  # [B, 2*D0, 128, 128]
            d1 = self.relu(self.bn_fusion1(self.fusion1(merged)))  # [B, D0, 128, 128] - 1×1融合
            if self.use_boundary_enhancement:
                d1 = self.boundary_enhance1(d1)  # [B, D0, 128, 128] - 精确边界定位（关键层）
            d1 = self.dec1(d1)  # [B, D0, 128, 128]
        else:
            # 传统模式: skip projection + concat + 融合到 D0
            skip1 = self.relu(self.bn_skip1(self.skip1(x1)))  # [B, D1, 128, 128]
            d1 = torch.cat([d1, skip1], dim=1)  # [B, D1+D1, 128, 128]
            d1 = self.relu(self.bn_merge1(self.merge1(d1)))  # [B, D0, 128, 128]
            d1 = self.dec1(d1)  # [B, D0, 128, 128]


        return d1


class JLCrossAttentionGate(nn.Module):
    VALID_JUNCTION_BRANCHES = {"conv3x3"}
    VALID_LINE_BRANCHES = {"conv7x7"}

    def __init__(self, channels, reduction=8, jl_reduction=4,
                 junction_branch="conv3x3", line_branch="conv7x7"):
        """
        Args:
            channels: 特征通道数
            reduction: 通道注意力的降维比例（默认 8）
            jl_reduction: JL 注意力的降维比例（默认 4，更强的表达能力）
        """
        super().__init__()

        self.channels = channels
        self.jl_dim = channels // jl_reduction  # JL 特征维度
        self.junction_branch_type = str(junction_branch).lower()
        self.line_branch_type = str(line_branch).lower()
        if self.junction_branch_type not in self.VALID_JUNCTION_BRANCHES:
            raise ValueError(
                f"Unknown junction branch {junction_branch!r}; expected {sorted(self.VALID_JUNCTION_BRANCHES)}"
            )
        if self.line_branch_type not in self.VALID_LINE_BRANCHES:
            raise ValueError(f"Unknown line branch {line_branch!r}; expected {sorted(self.VALID_LINE_BRANCHES)}")

        # ===== 1. 双向感知的通道注意力（保留原设计） =====
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )

        # Junction branch: 1x1 projection followed by 3x3 local modeling.
        self.junction_branch_skip = nn.Sequential(
            nn.Conv2d(channels, self.jl_dim, 1, bias=False),
            nn.BatchNorm2d(self.jl_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.jl_dim, self.jl_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.jl_dim),
            nn.ReLU(inplace=True)
        )

        # Line branch: 1x1 projection followed by 7x7 extended modeling.
        line_prefix = [
            nn.Conv2d(channels, self.jl_dim, 1, bias=False),
            nn.BatchNorm2d(self.jl_dim),
            nn.ReLU(inplace=True),
        ]
        line_model = [nn.Conv2d(self.jl_dim, self.jl_dim, 7, padding=3, bias=False)]
        self.line_branch_skip = nn.Sequential(
            *line_prefix,
            *line_model,
            nn.BatchNorm2d(self.jl_dim),
            nn.ReLU(inplace=True),
        )

        # 2.3 语义引导特征（from decoder：语义丰富）
        self.semantic_guide = nn.Sequential(
            nn.Conv2d(channels, self.jl_dim, 1, bias=False),
            nn.BatchNorm2d(self.jl_dim),
            nn.ReLU(inplace=True)
        )

        # 2.4 交叉注意力生成（Junction 引导）
        self.j_cross_att = None
        self.j_cross_att = nn.Sequential(
            nn.Conv2d(self.jl_dim * 2, self.jl_dim, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.jl_dim, 1, 1, bias=False),
            nn.Sigmoid()
        )

        # 2.5 交叉注意力生成（Line 引导）
        self.l_cross_att = None
        self.l_cross_att = nn.Sequential(
            nn.Conv2d(self.jl_dim * 2, self.jl_dim, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.jl_dim, 1, 1, bias=False),
            nn.Sigmoid()
        )

        # 可学习的融合权重（平衡 junction 和 line）
        self.jl_beta = nn.Parameter(torch.tensor(0.5))

    def forward(self, skip_feat, decoder_feat):
        combined = torch.cat([skip_feat, decoder_feat], dim=1)
        channel_att = self.channel_gate(combined)
        skip_modulated = skip_feat * channel_att
        semantic_guide = self.semantic_guide(decoder_feat)
        j_feat_skip = self.junction_branch_skip(skip_modulated)
        j_combined = torch.cat([j_feat_skip, semantic_guide], dim=1)
        j_spatial_att = self.j_cross_att(j_combined)
        l_feat_skip = self.line_branch_skip(skip_modulated)
        l_combined = torch.cat([l_feat_skip, semantic_guide], dim=1)
        l_spatial_att = self.l_cross_att(l_combined)
        jl_beta = torch.sigmoid(self.jl_beta)
        spatial_att = jl_beta * j_spatial_att + (1.0 - jl_beta) * l_spatial_att
        return skip_modulated * spatial_att


class SEAttentionGate(nn.Module):
    """传统 SE-enhanced Attention Gate（保留作为备选）

    使用简单的 max/avg pooling + 7×7 卷积
    参数量少（~98），但表达能力有限
    """
    def __init__(self, channels, reduction=8):
        """
        Args:
            channels: 特征通道数
            reduction: 通道降维比例（与 SE 保持一致）
        """
        super().__init__()

        # 1. 双向感知的通道注意力（继承自 SESkipFusion）
        # 同时考虑 skip 和 decoder 特征，做更智能的选择
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 全局池化
            nn.Conv2d(channels * 2, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()  # [0, 1]
        )

        # 2. 空间注意力（继承自 SESkipFusion）
        # 对于点线检测任务，空间定位至关重要
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()  # [0, 1]
        )

    def forward(self, skip_feat, decoder_feat):
        """
        Args:
            skip_feat: (B, C, H, W) - 编码器特征
            decoder_feat: (B, C, H, W) - 解码器特征

        Returns:
            skip_gated: (B, C, H, W) - 门控后的 skip 特征（未融合）

        流程：
        1. 双向感知通道注意力 -> 调制 skip
        2. 空间注意力 -> 过滤 skip 的空间位置
        3. 返回 gated skip（外部会 concat 并在 decoder block 内融合）
        """
        # === 阶段1: 双向感知的通道注意力 ===
        # 拼接 skip 和 decoder，让网络同时看到两者
        combined = torch.cat([skip_feat, decoder_feat], dim=1)  # (B, 2C, H, W)
        channel_att = self.channel_gate(combined)  # (B, C, 1, 1)

        # 通道调制：重要通道放大，不重要通道抑制
        skip_modulated = skip_feat * channel_att

        # === 阶段2: 空间注意力（Gate 机制） ===
        # 捕捉重要的空间位置（junction、line 的关键位置）
        max_pool = torch.max(skip_modulated, dim=1, keepdim=True)[0]  # (B, 1, H, W)
        avg_pool = torch.mean(skip_modulated, dim=1, keepdim=True)    # (B, 1, H, W)
        spatial_feat = torch.cat([max_pool, avg_pool], dim=1)  # (B, 2, H, W)
        spatial_att = self.spatial_attention(spatial_feat)     # (B, 1, H, W)

        # 应用空间门控：过滤掉不重要的空间位置
        skip_gated = skip_modulated * spatial_att  # (B, C, H, W)

        return skip_gated


class CBAM(nn.Module):
    """Convolutional Block Attention Module (CBAM)

    论文: CBAM: Convolutional Block Attention Module (ECCV 2018)
    链接: https://arxiv.org/abs/1807.06521

    核心设计:
    1. Channel Attention: 使用 max + avg pooling + 共享 MLP
    2. Spatial Attention: 使用 channel-wise max + avg pooling + conv
    3. 顺序应用: Channel -> Spatial (论文实验证明此顺序最优)

    适用场景:
    - Layer 5 瓶颈层 (8×8 分辨率)
    - 全局语义建模 + 空间位置精修
    """

    def __init__(self, channels, reduction=16, kernel_size=7):
        """
        Args:
            channels: 输入输出通道数
            reduction: 通道降维比例 (默认 16)
            kernel_size: 空间注意力卷积核大小 (默认 7)
        """
        super().__init__()

        # === Channel Attention Module ===
        self.channel_attention = ChannelAttention(channels, reduction)

        # === Spatial Attention Module ===
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) - 输入特征

        Returns:
            out: (B, C, H, W) - 经过 CBAM 调制的特征
        """
        # 先应用通道注意力
        x = self.channel_attention(x)  # (B, C, H, W)

        # 再应用空间注意力
        x = self.spatial_attention(x)  # (B, C, H, W)

        return x


class ChannelAttention(nn.Module):
    """CBAM 的通道注意力模块

    使用 max + avg pooling，然后共享 MLP，最后融合
    """

    def __init__(self, channels, reduction=8):
        super().__init__()

        # 共享 MLP: C -> C/r -> C
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)

        Returns:
            out: (B, C, H, W) - 通道调制后的特征
        """
        # 两个池化分支
        avg_out = self.mlp(self.avg_pool(x))  # (B, C, 1, 1)
        max_out = self.mlp(self.max_pool(x))  # (B, C, 1, 1)

        # 融合并激活
        channel_att = self.sigmoid(avg_out + max_out)  # (B, C, 1, 1)

        return x * channel_att  # 广播乘法


class SpatialAttention(nn.Module):
    """CBAM 的空间注意力模块

    沿通道维度做 max + avg pooling，然后用卷积生成空间注意力图
    """

    def __init__(self, kernel_size=7):
        super().__init__()

        assert kernel_size in (3, 7), "kernel_size must be 3 or 7"
        padding = (kernel_size - 1) // 2

        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)

        Returns:
            out: (B, C, H, W) - 空间调制后的特征
        """
        # 沿通道维度池化
        avg_out = torch.mean(x, dim=1, keepdim=True)  # (B, 1, H, W)
        max_out = torch.max(x, dim=1, keepdim=True)[0]  # (B, 1, H, W)

        # 拼接并卷积
        spatial_feat = torch.cat([avg_out, max_out], dim=1)  # (B, 2, H, W)
        spatial_att = self.sigmoid(self.conv(spatial_feat))  # (B, 1, H, W)

        return x * spatial_att  # 广播乘法


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling (DeepLabv3+)

    论文: Rethinking Atrous Convolution for Semantic Image Segmentation
    链接: https://arxiv.org/abs/1706.05587

    核心设计:
    1. 多个并行的空洞卷积分支，不同膨胀率捕捉不同尺度
    2. 全局平均池化分支，捕捉全局上下文
    3. 1×1卷积融合所有分支

    适用场景:
    - Layer 5瓶颈层（8×8分辨率）
    - 需要大感受野来捕捉长线段
    - 多尺度特征融合

    参数量: ~200K (相比原来的简单卷积~150K)
    """

    def __init__(self, in_channels, out_channels, atrous_rates=[6, 12, 18]):
        """
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            atrous_rates: 空洞卷积的膨胀率列表 (默认[6, 12, 18])
        """
        super().__init__()

        modules = []

        # 1×1卷积分支
        modules.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ))

        # 多个空洞卷积分支
        for rate in atrous_rates:
            modules.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=rate, dilation=rate, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ))

        self.convs = nn.ModuleList(modules)

        # 全局平均池化分支
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # 融合所有分支 (1 + len(atrous_rates) + 1 = 5个分支)
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * (len(atrous_rates) + 2), out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)  # 防止过拟合
        )

    def forward(self, x):
        """
        Args:
            x: (B, C_in, H, W)

        Returns:
            out: (B, C_out, H, W)
        """
        res = []

        # 各个卷积分支
        for conv in self.convs:
            res.append(conv(x))

        # 全局池化分支
        global_feat = self.global_pool(x)
        global_feat = F.interpolate(global_feat, size=x.shape[-2:], mode='bilinear', align_corners=False)
        res.append(global_feat)

        # 拼接并融合
        res = torch.cat(res, dim=1)
        out = self.project(res)

        return out


class BoundaryEnhancement(nn.Module):
    """边界增强模块

    核心思想:
    - 线段是1-2像素宽的细长结构，边界特征至关重要
    - 使用多尺度卷积显式提取边缘特征
    - 融合原始特征和边缘特征

    设计:
    1. 边缘检测分支: 3×3卷积提取边缘
    2. 细节保留分支: 1×1卷积保留原始信息
    3. 自适应融合

    适用场景:
    - 高分辨率层（128×128, 64×64）
    - 需要精确定位线段边界

    参数量: ~50K
    """

    def __init__(self, channels):
        """
        Args:
            channels: 输入输出通道数
        """
        super().__init__()

        # 边缘检测分支（模拟Sobel算子）
        self.edge_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

        # 细节保留分支
        self.detail_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

        # 融合层（自适应加权）
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

        # 可学习的边缘权重
        self.edge_weight = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)

        Returns:
            out: (B, C, H, W) - 边界增强后的特征
        """
        # 边缘特征
        edge_feat = self.edge_conv(x)

        # 细节特征
        detail_feat = self.detail_conv(x)

        # 拼接融合
        fused = torch.cat([edge_feat, detail_feat], dim=1)
        out = self.fusion(fused)

        # 残差连接（保留原始特征）
        alpha = torch.sigmoid(self.edge_weight)  # [0, 1]
        out = alpha * out + (1 - alpha) * x

        return out


class SEFusion(nn.Module):
    """SE增强的特征融合模块（轻量级）

    核心思想:
    - 在concat之前，用SE模块自适应筛选SuperPoint特征的重要通道
    - 抑制冗余/无关特征，增强对Line检测有用的通道
    - 参数量极小（~1-2K per fusion）

    适用场景:
    - SuperPoint特征是冻结的，可能包含对Line任务无关的信息
    - 需要轻量级融合，避免参数爆炸

    参数量: ~1.5K (相比FPN的50K)
    """

    def __init__(self, sp_channels, reduction=4):
        """
        Args:
            sp_channels: SuperPoint特征的通道数
            reduction: SE降维比例（默认4，平衡表达能力和参数量）
        """
        super().__init__()

        # SE模块: 全局池化 + MLP + Sigmoid
        # 作用: 为每个通道生成重要性权重 [0, 1]
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # (B, C, H, W) -> (B, C, 1, 1)
            nn.Conv2d(sp_channels, sp_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(sp_channels // reduction, sp_channels, 1, bias=False),
            nn.Sigmoid()  # 通道权重 [0, 1]
        )

    def forward(self, sp_feat):
        """
        Args:
            sp_feat: SuperPoint特征 (B, C_sp, H, W)

        Returns:
            weighted_feat: SE加权后的特征 (B, C_sp, H, W)
        """
        # 计算通道权重
        weight = self.se(sp_feat)  # (B, C_sp, 1, 1)

        # 加权调制: 重要通道放大，无关通道抑制
        weighted_feat = sp_feat * weight  # 广播乘法

        return weighted_feat


class PointLineNet(nn.Module):

    def __init__(self, head, cfg=None):
        super().__init__()
        if cfg is None:
            base_channels = 128
            stem_channels = 32
            gate_layout = ("se", "jla", "jla")
            junction_branch = "conv3x3"
            line_branch = "conv7x7"
            jl_reduction = 4
            use_strip_pooling = True
            use_boundary_enhancement = True
            use_aspp = True
            use_cbam = True
            use_deep_supervision = False
        else:
            variant = cfg.MODEL.JLANET
            base_channels = int(variant.BASE_CHANNELS)
            stem_channels = int(variant.STEM_CHANNELS)
            gate_layout = tuple(variant.GATE_LAYOUT)
            junction_branch = variant.JUNCTION_BRANCH
            line_branch = variant.LINE_BRANCH
            jl_reduction = int(variant.JL_REDUCTION)
            use_strip_pooling = bool(variant.USE_STRIP_POOLING)
            use_boundary_enhancement = bool(variant.USE_BOUNDARY_ENHANCEMENT)
            use_aspp = bool(variant.USE_ASPP)
            use_cbam = bool(variant.USE_CBAM)
            use_deep_supervision = bool(variant.USE_DEEP_SUPERVISION)
        if base_channels < 16 or stem_channels < 8:
            raise ValueError("JLANET BASE_CHANNELS and STEM_CHANNELS are implausibly small")
        self.variant_spec = {
            "base_channels": base_channels,
            "stem_channels": stem_channels,
            "gate_layout": gate_layout,
            "junction_branch": str(junction_branch),
            "line_branch": str(line_branch),
            "jl_reduction": jl_reduction,
            "use_strip_pooling": use_strip_pooling,
            "use_boundary_enhancement": use_boundary_enhancement,
            "use_aspp": use_aspp,
            "use_cbam": use_cbam,
            "use_deep_supervision": use_deep_supervision,
        }
        if use_deep_supervision:
            raise ValueError("The final JLANet does not use deep supervision")
        self.use_deep_supervision = False
        self.point_detector = SuperPoint({})
        for param in self.point_detector.parameters():
            param.requires_grad = False

        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # === SE融合模块（轻量级）===
        # Layer 2: 对features[1] (64ch) 做SE加权
        # Layer 3: 对features[2] (128ch) 做SE加权
        self.se_fusion2 = SEFusion(sp_channels=64, reduction=4)   # 参数量: ~1K
        self.se_fusion3 = SEFusion(sp_channels=128, reduction=4)  # 参数量: ~2K

        # === Layer 1 处理 (H, W) ===
        self.conv1a = nn.Conv2d(64, stem_channels, kernel_size=3, stride=1, padding=1)
        self.bn1a = nn.BatchNorm2d(stem_channels)
        self.conv1b = nn.Conv2d(stem_channels, stem_channels, kernel_size=3, stride=1, padding=1)
        self.bn1b = nn.BatchNorm2d(stem_channels)

        # === Layer 2 处理 (H/2, W/2) ===
        # 输入: x1 pool (32) + SE增强的features[1] (64) = 96 channels
        self.conv2a = nn.Conv2d(stem_channels + 64, base_channels, kernel_size=3, stride=1, padding=1)
        self.bn2a = nn.BatchNorm2d(base_channels)
        self.conv2b = nn.Conv2d(base_channels, base_channels, kernel_size=3, stride=1, padding=1)
        self.bn2b = nn.BatchNorm2d(base_channels)

        # === Stack1: 主干特征提取网络 ===
        # 输入: x2 pool (128) + SE增强的features[2] (128) = 256 channels
        # 深度监督由配置显式控制；最终实验协议默认关闭。
        self.stack1 = EfficientUNet(
            input_channel=base_channels + 128,
            conv_channel=base_channels,
            output_channel=base_channels,
            layer_num=4,
            use_skip_attention=True,
            use_deep_supervision=use_deep_supervision,
            use_aspp=use_aspp,
            use_boundary_enhancement=use_boundary_enhancement,
            use_strip_pooling=use_strip_pooling,
            use_cbam=use_cbam,
            gate_layout=gate_layout,
            junction_branch=junction_branch,
            line_branch=line_branch,
            jl_reduction=jl_reduction,
        )

        # 主输出预测头
        self.fc1 = nn.Conv2d(base_channels, 256, kernel_size=1)
        self.score1 = head(256, 9)


    def forward(self, image):
        # 性能分析代码（已禁用）
        # torch.cuda.synchronize()
        # t0 = time.time()

        # === 阶段1: SuperPoint特征提取 ===
        points = self.point_detector(image[:, :1, ...])

        # 性能分析代码（已禁用）
        # torch.cuda.synchronize()
        # t1 = time.time()

        features = points['features']  # [feat0, feat1, feat2]

        # === 阶段2: Layer 1 处理 ===
        x1 = self.relu(self.bn1a(self.conv1a(features[0])))  # (B, 32, H, W)
        x1 = self.relu(self.bn1b(self.conv1b(x1)))           # (B, 32, H, W)

        # === 阶段3: Layer 2 融合（SE增强）===
        x2 = self.pool(x1)  # (B, 32, H/2, W/2)

        # SE增强: 自适应筛选SuperPoint特征的重要通道
        feat2_weighted = self.se_fusion2(features[1])  # (B, 64, H/2, W/2)

        # Concat融合
        x2 = torch.cat([x2, feat2_weighted], dim=1)  # (B, 96, H/2, W/2) = 32 + 64
        x2 = self.relu(self.bn2a(self.conv2a(x2)))   # (B, 128, H/2, W/2)
        x2 = self.relu(self.bn2b(self.conv2b(x2)))   # (B, 128, H/2, W/2)

        # === 阶段4: Layer 3 融合（SE增强）===
        x3 = self.pool(x2)  # (B, 128, H/4, W/4)

        # SE增强: 自适应筛选SuperPoint特征的重要通道
        feat3_weighted = self.se_fusion3(features[2])  # (B, 128, H/4, W/4)

        # Concat融合
        x3 = torch.cat([x3, feat3_weighted], dim=1)  # (B, 256, H/4, W/4) = 128 + 128

        # 性能分析代码（已禁用）
        # torch.cuda.synchronize()
        # t2 = time.time()

        # === 阶段5: Stack1主干网络 ===
        # The final model returns only the main tensor in both train and eval.
        stack1_out = self.stack1(
            x3,
            return_aux=self.training and self.use_deep_supervision,
        )

        x_stack1 = stack1_out
        x_stack1_ = self.fc1(x_stack1)
        score1 = self.score1(x_stack1_)

        # Stack2: refine based on Stack1 output only (no intermediate features)
        # x_stack2 = self.stack2(x_stack1)  # [B, 128, H/4, W/4]
        # x_stack2_ = self.fc2(x_stack2)
        # score2 = self.score1(x_stack2_)

        # 性能分析代码（已禁用）
        # torch.cuda.synchronize()
        # t3 = time.time()
        # dt1 = t1 - t0
        # dt2 = t2 - t1
        # dt3 = t3 - t2
        # print("dt1 = {}, dt2 = {}, dt3 = {}".format(dt1*1000, dt2*1000, dt3*1000))

        # Return both scores for intermediate supervision
        return [score1], x_stack1_

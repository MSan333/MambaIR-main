r"""小波工具 + 跨频带交互模块

创新点1: 小波域双分支 (Wavelet Dual-Branch)
创新点3: 跨频带交互 (Cross-Band Interaction)

核心改进:
  - DWT在浅层特征上做(不是深层特征),提取的是真实的频率成分
  - LL分支用标准Mamba建模全局结构, HF分支用轻量模块恢复细节
  - 跨频带交叉注意力让两个分支互相增强
  - IDWT重建回原始分辨率,无信息损失
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class HaarDWT2D(nn.Module):
    """2D Haar离散小波变换

    将输入 [B, C, H, W] 分解为:
      LL: [B, C, H/2, W/2]  低频(全局结构)
      LH: [B, C, H/2, W/2]  水平高频(水平边缘)
      HL: [B, C, H/2, W/2]  垂直高频(垂直边缘)
      HH: [B, C, H/2, W/2]  对角高频(对角纹理)
    """

    def __init__(self):
        super().__init__()
        ll = torch.tensor([[1, 1], [1, 1]], dtype=torch.float32) * 0.5
        lh = torch.tensor([[-1, -1], [1, 1]], dtype=torch.float32) * 0.5
        hl = torch.tensor([[-1, 1], [-1, 1]], dtype=torch.float32) * 0.5
        hh = torch.tensor([[1, -1], [-1, 1]], dtype=torch.float32) * 0.5
        for name, filt in [('ll', ll), ('lh', lh), ('hl', hl), ('hh', hh)]:
            self.register_buffer(name, filt.unsqueeze(0).unsqueeze(0))

    def forward(self, x):
        """前向传播

        Args:
            x: [B, C, H, W]
        Returns:
            ll, lh, hl, hh: 各 [B, C, H/2, W/2]
        """
        B, C, H, W = x.shape
        if H % 2 != 0:
            x = F.pad(x, (0, 0, 0, 1), mode='reflect')
        if W % 2 != 0:
            x = F.pad(x, (0, 1, 0, 0), mode='reflect')
        H, W = x.shape[2], x.shape[3]

        x_flat = x.reshape(B * C, 1, H, W)
        ll = F.conv2d(x_flat, self.ll, stride=2).reshape(B, C, H // 2, W // 2)
        lh = F.conv2d(x_flat, self.lh, stride=2).reshape(B, C, H // 2, W // 2)
        hl = F.conv2d(x_flat, self.hl, stride=2).reshape(B, C, H // 2, W // 2)
        hh = F.conv2d(x_flat, self.hh, stride=2).reshape(B, C, H // 2, W // 2)
        return ll, lh, hl, hh


class HaarIWT2D(nn.Module):
    """2D Haar逆小波变换

    将 LL, LH, HL, HH [B, C, H/2, W/2] 重建为 [B, C, H, W]
    """

    def forward(self, ll, lh, hl, hh):
        B, C, H2, W2 = ll.shape
        H, W = H2 * 2, W2 * 2
        out = torch.zeros(B, C, H, W, device=ll.device, dtype=ll.dtype)

        # 逆Haar变换: 4个子带交织回原始分辨率
        out[:, :, 0::2, 0::2] = (ll - lh - hl + hh) * 0.5
        out[:, :, 0::2, 1::2] = (ll - lh + hl - hh) * 0.5
        out[:, :, 1::2, 0::2] = (ll + lh - hl - hh) * 0.5
        out[:, :, 1::2, 1::2] = (ll + lh + hl + hh) * 0.5
        return out


class CrossBandInteraction(nn.Module):
    """跨频带交互模块 (Cross-Band Interaction)

    创新点3: 让LL(结构)和HF(细节)分支通过交叉注意力互相增强

    LL → Q, HF → K,V  =>  LL从HF获取细节增强
    HF → Q, LL → K,V  =>  HF从LL获取全局上下文

    Args:
        dim: 通道数
        num_heads: 注意力头数
        reduction: 内部降维比例(减少参数量)
    """

    def __init__(self, dim, num_heads=4, reduction=2):
        super().__init__()
        inner_dim = dim // reduction

        # LL → HF 方向: LL提供全局上下文给HF
        self.norm_ll_2_hf = nn.LayerNorm(dim)
        self.norm_hf_for_ll = nn.LayerNorm(dim)
        self.q_ll = nn.Linear(dim, inner_dim)
        self.kv_hf = nn.Linear(dim, inner_dim * 2)
        self.proj_ll2hf = nn.Linear(inner_dim, dim)
        self.scale = inner_dim ** -0.5

        # HF → LL 方向: HF提供细节给LL
        self.norm_hf_2_ll = nn.LayerNorm(dim)
        self.norm_ll_for_hf = nn.LayerNorm(dim)
        self.q_hf = nn.Linear(dim, inner_dim)
        self.kv_ll = nn.Linear(dim, inner_dim * 2)
        self.proj_hf2ll = nn.Linear(inner_dim, dim)

        # 可学习缩放(初始化为0,训练初期等价于无交互)
        self.gamma_ll = nn.Parameter(torch.zeros(1))
        self.gamma_hf = nn.Parameter(torch.zeros(1))

    def forward(self, ll_feat, hf_feat):
        """
        Args:
            ll_feat: [B, L, C] LL分支特征
            hf_feat: [B, L, C] HF分支特征
        Returns:
            ll_out, hf_out: [B, L, C] 增强后的两个分支
        """
        # HF → LL: HF的细节信息增强LL
        q = self.q_hf(self.norm_hf_2_ll(hf_feat))
        kv = self.kv_ll(self.norm_ll_for_hf(ll_feat))
        k, v = kv.chunk(2, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        ll_boost = self.proj_hf2ll(attn @ v)
        ll_out = ll_feat + self.gamma_ll * ll_boost

        # LL → HF: LL的全局上下文增强HF
        q = self.q_ll(self.norm_ll_2_hf(ll_feat))
        kv = self.kv_hf(self.norm_hf_for_ll(hf_feat))
        k, v = kv.chunk(2, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        hf_boost = self.proj_ll2hf(attn @ v)
        hf_out = hf_feat + self.gamma_hf * hf_boost

        return ll_out, hf_out


class HFLightweightBlock(nn.Module):
    """高频轻量处理块

    用深度可分离卷积 + SE注意力处理高频信息
    不用Mamba(Mamba对高频细节建模不如局部卷积高效)

    Args:
        dim: 通道数
    """

    def __init__(self, dim, kernel_size=5):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm1 = nn.GroupNorm(dim // 4 if dim >= 4 else 1, dim)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(dim, dim, 1)
        self.norm2 = nn.GroupNorm(dim // 4 if dim >= 4 else 1, dim)

        # SE注意力(自适应选择高频通道)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // 4, 1),
            nn.GELU(),
            nn.Conv2d(dim // 4, dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        """x: [B, C, H, W]"""
        residual = x
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = x * self.se(x)
        return x + residual

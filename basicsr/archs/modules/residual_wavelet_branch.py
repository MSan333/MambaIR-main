"""Loss-preserving residual wavelet branch for lightweight SR."""
import torch
import torch.nn as nn

from basicsr.archs.modules.wavelet_utils import HaarDWT2D, HaarIWT2D


class _ZeroInitResidual(nn.Module):
    def __init__(self, channels, groups=1, kernel_size=3):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size, 1, kernel_size // 2,
                      groups=channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, groups=groups),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, groups=groups),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x):
        return self.body(x)


class _CrossBandModulation(nn.Module):
    def __init__(self, in_channels, out_channels, groups=1):
        super().__init__()
        hidden = max(in_channels // 4, 8)
        self.body = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, 2 * out_channels, 1, groups=groups),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, source, target):
        scale, bias = self.body(source).chunk(2, dim=1)
        return target * torch.tanh(scale) + bias


class LossPreservingResidualWaveletBranch(nn.Module):
    """Process true Haar bands while keeping an explicit identity bypass.

    All learned residual heads are zero-initialized.  Consequently this branch
    returns an exact (up to floating-point roundoff) zero residual at
    initialization instead of forcing all information through a bottleneck.
    """

    def __init__(self, dim, kernel_size=3):
        super().__init__()
        self.dwt = HaarDWT2D()
        self.iwt = HaarIWT2D()
        self.ll_residual = _ZeroInitResidual(dim, kernel_size=kernel_size)
        self.hf_residual = _ZeroInitResidual(
            3 * dim, groups=3, kernel_size=kernel_size)
        self.ll_to_hf = _CrossBandModulation(dim, 3 * dim, groups=3)
        self.hf_to_ll = _CrossBandModulation(3 * dim, dim)
        self.residual_scale = nn.Parameter(torch.ones(1))

    def forward(self, x):
        height, width = x.shape[-2:]
        ll, lh, hl, hh = self.dwt(x)
        hf = torch.cat([lh, hl, hh], dim=1)

        ll_delta = self.ll_residual(ll) + self.hf_to_ll(hf, ll)
        hf_delta = self.hf_residual(hf) + self.ll_to_hf(ll, hf)
        hf_out = hf + hf_delta
        lh_out, hl_out, hh_out = hf_out.chunk(3, dim=1)
        reconstructed = self.iwt(ll + ll_delta, lh_out, hl_out, hh_out)
        reconstructed = reconstructed[..., :height, :width]
        return self.residual_scale * (reconstructed - x)

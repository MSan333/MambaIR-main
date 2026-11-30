"""Error-conditioned high-frequency residual correction (EC-HFRC)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _dwt(x):
    a = x[:, :, 0::2, 0::2]
    b = x[:, :, 0::2, 1::2]
    c = x[:, :, 1::2, 0::2]
    d = x[:, :, 1::2, 1::2]
    return ((a + b + c + d) * 0.5,
            (-a - b + c + d) * 0.5,
            (-a + b - c + d) * 0.5,
            (a - b - c + d) * 0.5)


def _iwt(ll, lh, hl, hh):
    batch, channels, height, width = ll.shape
    output = ll.new_empty(batch, channels, height * 2, width * 2)
    output[:, :, 0::2, 0::2] = (ll - lh - hl + hh) * 0.5
    output[:, :, 0::2, 1::2] = (ll - lh + hl - hh) * 0.5
    output[:, :, 1::2, 0::2] = (ll + lh - hl - hh) * 0.5
    output[:, :, 1::2, 1::2] = (ll + lh + hl + hh) * 0.5
    return output


class _DirectionalBandBlock(nn.Module):
    def __init__(self, dim, kernel_size):
        super().__init__()
        padding = tuple(size // 2 for size in kernel_size)
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size, padding=padding, groups=dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1),
        )

    def forward(self, x):
        return self.body(x)


class ErrorConditionedHFResidualCorrection(nn.Module):
    """Correct only directional Haar high bands under a learned error gate.

    The LL band is an exact identity path.  The final correction projection is
    zero-initialized, so inserting the module cannot disturb a starting model.
    """

    def __init__(self, dim, gate_bias=-1.5):
        super().__init__()
        self.lh_block = _DirectionalBandBlock(dim, (3, 1))
        self.hl_block = _DirectionalBandBlock(dim, (1, 3))
        self.hh_block = _DirectionalBandBlock(dim, (3, 3))
        hidden = max(dim // 4, 8)
        self.error_gate = nn.Sequential(
            nn.Conv2d(5, hidden, 3, 1, 1), nn.GELU(),
            nn.Conv2d(hidden, 3 * dim, 1))
        nn.init.constant_(self.error_gate[-1].bias, float(gate_bias))
        self.correction = nn.Conv2d(
            3 * dim, 3 * dim, 1, groups=3, bias=True)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)
        self.residual_scale = nn.Parameter(torch.ones(1))

    def forward(self, x):
        original_height, original_width = x.shape[-2:]
        if original_height % 2 or original_width % 2:
            x_padded = F.pad(
                x, (0, original_width % 2, 0, original_height % 2),
                mode='reflect')
        else:
            x_padded = x
        ll, lh, hl, hh = _dwt(x_padded)

        mean = F.avg_pool2d(x_padded, 3, 1, 1)
        variance = F.avg_pool2d((x_padded - mean).square(), 2, 2).mean(1, keepdim=True)
        band_energy = torch.cat([
            lh.abs().mean(1, keepdim=True),
            hl.abs().mean(1, keepdim=True),
            hh.abs().mean(1, keepdim=True)], dim=1)
        gx = F.pad(x_padded[:, :, :, 1:] - x_padded[:, :, :, :-1], (0, 1, 0, 0))
        gy = F.pad(x_padded[:, :, 1:, :] - x_padded[:, :, :-1, :], (0, 0, 0, 1))
        gradient = F.avg_pool2d(
            (gx.abs() + gy.abs()).mean(1, keepdim=True), 2, 2)
        uncertainty = torch.cat([band_energy, variance, gradient], dim=1)
        gate = torch.sigmoid(self.error_gate(uncertainty))

        candidates = torch.cat([
            self.lh_block(lh), self.hl_block(hl), self.hh_block(hh)], dim=1)
        delta = self.correction(candidates) * gate
        delta_lh, delta_hl, delta_hh = delta.chunk(3, dim=1)
        reconstructed = _iwt(
            ll, lh + delta_lh, hl + delta_hl, hh + delta_hh)
        reconstructed = reconstructed[:, :, :original_height, :original_width]
        return self.residual_scale * (reconstructed - x)

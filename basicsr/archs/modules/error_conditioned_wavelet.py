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
    """Long directional context followed by an isotropic local refinement."""

    def __init__(self, dim, directional_kernel):
        super().__init__()
        directional_padding = tuple(size // 2 for size in directional_kernel)
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim, directional_kernel,
                      padding=directional_padding, groups=dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1),
        )

    def forward(self, x):
        return self.body(x)


class ErrorConditionedHFResidualCorrection(nn.Module):
    """Correct directional Haar high bands while preserving LL exactly.

    A parameter-free LL edge map conditions the error gate, transferring
    structure without modifying the low-frequency band.  The final correction
    projection is zero-initialized, giving an exact identity insertion point.
    """

    def __init__(self, dim, gate_bias=-1.5):
        super().__init__()
        # LH responds to vertical changes (horizontal edges), hence 1x7 follows
        # their long axis.  HL uses the transposed orientation.
        self.lh_block = _DirectionalBandBlock(dim, (1, 7))
        self.hl_block = _DirectionalBandBlock(dim, (7, 1))
        self.hh_block = _DirectionalBandBlock(dim, (5, 5))
        hidden = max(dim // 4, 8)
        self.error_gate = nn.Sequential(
            nn.Conv2d(6, hidden, 3, 1, 1), nn.GELU(),
            nn.Conv2d(hidden, 3 * dim, 1))
        nn.init.constant_(self.error_gate[-1].bias, float(gate_bias))
        self.correction = nn.Conv2d(
            3 * dim, 3 * dim, 1, groups=3, bias=True)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)
        self.residual_scale = nn.Parameter(torch.ones(1))
        self.last_gate_mean = None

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
        variance = F.avg_pool2d(
            (x_padded - mean).square(), 2, 2).mean(1, keepdim=True)
        band_energy = torch.cat([
            lh.abs().mean(1, keepdim=True),
            hl.abs().mean(1, keepdim=True),
            hh.abs().mean(1, keepdim=True)], dim=1)
        gx = F.pad(
            x_padded[:, :, :, 1:] - x_padded[:, :, :, :-1],
            (0, 1, 0, 0))
        gy = F.pad(
            x_padded[:, :, 1:, :] - x_padded[:, :, :-1, :],
            (0, 0, 0, 1))
        gradient = F.avg_pool2d(
            (gx.abs() + gy.abs()).mean(1, keepdim=True), 2, 2)
        ll_edge = (ll - F.avg_pool2d(ll, 3, 1, 1)).abs().mean(
            1, keepdim=True)
        uncertainty = torch.cat([
            band_energy, variance, gradient, ll_edge], dim=1)
        gate = torch.sigmoid(self.error_gate(uncertainty))
        self.last_gate_mean = gate.mean().detach()

        candidates = torch.cat([
            self.lh_block(lh), self.hl_block(hl), self.hh_block(hh)], dim=1)
        delta = self.correction(candidates) * gate
        delta_lh, delta_hl, delta_hh = delta.chunk(3, dim=1)
        reconstructed = _iwt(
            ll, lh + delta_lh, hl + delta_hl, hh + delta_hh)
        reconstructed = reconstructed[:, :, :original_height, :original_width]
        return self.residual_scale * (reconstructed - x)

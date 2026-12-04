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


class _SharedLargeKernelBandInteraction(nn.Module):
    """Low-rank large-kernel context shared by the three Haar HF bands.

    Only a fraction of the channels is processed by the expensive spatial
    filter.  The same 13x13 depth-wise kernel is reused for LH, HL and HH and
    a grouped 1x1 projection then exchanges information between the three
    bands at each reduced channel.  The final projection is zero-initialized,
    so enabling this branch on a v2.1 checkpoint preserves its output exactly
    at initialization.
    """

    def __init__(self, dim, ratio=0.25, kernel_size=13):
        super().__init__()
        if not 0 < ratio <= 1:
            raise ValueError(f'large-kernel ratio must be in (0, 1], got {ratio}.')
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError(
                f'large-kernel size must be an odd integer >= 3, got {kernel_size}.')

        reduced_dim = max(1, min(dim, int(round(dim * ratio))))
        self.dim = int(dim)
        self.reduced_dim = reduced_dim
        self.reduce = nn.Conv2d(dim, reduced_dim, 1)
        self.large_kernel = nn.Conv2d(
            reduced_dim, reduced_dim, kernel_size,
            padding=kernel_size // 2, groups=reduced_dim)
        self.local_kernel = nn.Conv2d(
            reduced_dim, reduced_dim, 3, padding=1, groups=reduced_dim)
        # Arrange the tensor as [channel, band] before this grouped projection;
        # every group therefore learns a 3x3 LH/HL/HH mixing matrix.
        self.band_mixer = nn.Conv2d(
            3 * reduced_dim, 3 * reduced_dim, 1, groups=reduced_dim)
        self.expand = nn.Conv2d(reduced_dim, dim, 1)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, lh, hl, hh):
        batch, _, height, width = lh.shape
        bands = torch.stack([lh, hl, hh], dim=1)
        bands = bands.reshape(batch * 3, self.dim, height, width)
        reduced = self.reduce(bands)
        reduced = F.gelu(self.large_kernel(reduced) + self.local_kernel(reduced))
        reduced = reduced.view(
            batch, 3, self.reduced_dim, height, width)
        reduced = reduced.permute(0, 2, 1, 3, 4).reshape(
            batch, 3 * self.reduced_dim, height, width)
        mixed = self.band_mixer(reduced)
        mixed = mixed.view(
            batch, self.reduced_dim, 3, height, width)
        mixed = mixed.permute(0, 2, 1, 3, 4).reshape(
            batch * 3, self.reduced_dim, height, width)
        mixed = self.expand(F.gelu(mixed))
        return mixed.view(batch, 3, self.dim, height, width).unbind(dim=1)


class ErrorConditionedHFResidualCorrection(nn.Module):
    """Correct directional Haar high bands while preserving LL exactly.

    A parameter-free LL edge map conditions the error gate, transferring
    structure without modifying the low-frequency band.  The final correction
    projection is zero-initialized, giving an exact identity insertion point.
    """

    def __init__(self, dim, gate_bias=-1.5,
                 use_shared_large_kernel=False,
                 large_kernel_ratio=0.25, large_kernel_size=13):
        super().__init__()
        # LH responds to vertical changes (horizontal edges), hence 1x7 follows
        # their long axis.  HL uses the transposed orientation.
        self.lh_block = _DirectionalBandBlock(dim, (1, 7))
        self.hl_block = _DirectionalBandBlock(dim, (7, 1))
        self.hh_block = _DirectionalBandBlock(dim, (5, 5))
        self.use_shared_large_kernel = bool(use_shared_large_kernel)
        if self.use_shared_large_kernel:
            self.shared_large_kernel = _SharedLargeKernelBandInteraction(
                dim, ratio=large_kernel_ratio,
                kernel_size=large_kernel_size)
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

        candidate_lh = self.lh_block(lh)
        candidate_hl = self.hl_block(hl)
        candidate_hh = self.hh_block(hh)
        if self.use_shared_large_kernel:
            context_lh, context_hl, context_hh = self.shared_large_kernel(
                lh, hl, hh)
            candidate_lh = candidate_lh + context_lh
            candidate_hl = candidate_hl + context_hl
            candidate_hh = candidate_hh + context_hh
        candidates = torch.cat([
            candidate_lh, candidate_hl, candidate_hh], dim=1)
        delta = self.correction(candidates) * gate
        delta_lh, delta_hl, delta_hh = delta.chunk(3, dim=1)
        reconstructed = _iwt(
            ll, lh + delta_lh, hl + delta_hl, hh + delta_hh)
        reconstructed = reconstructed[:, :, :original_height, :original_width]
        return self.residual_scale * (reconstructed - x)

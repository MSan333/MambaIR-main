"""Texture-gated self-similarity correlation loss for deterministic SR.

The loss adapts the correlation-alignment idea used by CASR (CVPR 2026) to
pixel-fidelity super-resolution.  It has no learnable parameters and is used
only during training.  Correlations are evaluated at two complementary
scales:

* local correlations between a small, fixed set of neighbouring patches;
* global correlations on a bounded adaptive grid.

The bounded grid is important: it avoids constructing an ``(H*W)^2`` matrix
for a 192-pixel training crop.  With the defaults, the largest matrix is only
``12^2 x 12^2`` per image.  A target-derived texture gate suppresses the loss
on flat regions, where self-similarity constraints otherwise tend to lower the
PSNR ceiling.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from basicsr.utils.registry import LOSS_REGISTRY


def _to_luma(image):
    """Convert an RGB tensor to a differentiable Y-like luminance tensor."""
    if image.ndim != 4:
        raise ValueError(f'Expected BCHW input, got shape {tuple(image.shape)}.')
    if image.shape[1] == 1:
        return image
    if image.shape[1] < 3:
        return image.mean(dim=1, keepdim=True)
    weights = image.new_tensor((0.299, 0.587, 0.114)).view(1, 3, 1, 1)
    return (image[:, :3] * weights).sum(dim=1, keepdim=True)


def _haar_high_energy(luma):
    """Return mean absolute Haar high-band energy at half resolution."""
    height, width = luma.shape[-2:]
    pad_h, pad_w = height % 2, width % 2
    if pad_h or pad_w:
        luma = F.pad(luma, (0, pad_w, 0, pad_h), mode='replicate')
    a = luma[:, :, 0::2, 0::2]
    b = luma[:, :, 0::2, 1::2]
    c = luma[:, :, 1::2, 0::2]
    d = luma[:, :, 1::2, 1::2]
    lh = (-a - b + c + d).abs()
    hl = (-a + b - c + d).abs()
    hh = (a - b - c + d).abs()
    return (lh + hl + hh) / 6.0


@LOSS_REGISTRY.register()
class TextureSelfSimilarityLoss(nn.Module):
    """Align texture-gated patch correlations of SR and HR images.

    Args:
        loss_weight (float): Overall loss multiplier.
        patch_size (int): Odd patch size used to form normalized descriptors.
        downsample (int): Average-pooling factor before patch extraction.
        max_grid_size (int): Maximum side length of the global correlation
            grid.  Its memory is O(``max_grid_size**4``), independent of the
            original crop size.
        neighbor_radius (int): Include local offsets up to this radius.  Values
            one and two are supported and inexpensive.
        local_weight (float): Weight of local-neighbour correlation alignment.
        global_weight (float): Weight of bounded global correlation alignment.
        texture_temperature (float): Controls target texture-gate saturation.
        texture_floor (float): Optional minimum gate.  Keep zero for strict
            suppression on perfectly flat regions.
        lr_prior_weight (float): Optional blend of LR self-correlation into the
            global target.  Zero disables the LR prior.
        eps (float): Numerical stability constant.
    """

    def __init__(self,
                 loss_weight=1.0,
                 patch_size=3,
                 downsample=4,
                 max_grid_size=12,
                 neighbor_radius=2,
                 local_weight=1.0,
                 global_weight=0.25,
                 texture_temperature=1.0,
                 texture_floor=0.0,
                 lr_prior_weight=0.0,
                 eps=1e-6):
        super().__init__()
        if patch_size < 1 or patch_size % 2 != 1:
            raise ValueError('patch_size must be a positive odd integer.')
        if downsample < 1:
            raise ValueError('downsample must be at least one.')
        if max_grid_size < 2:
            raise ValueError('max_grid_size must be at least two.')
        if neighbor_radius not in (1, 2):
            raise ValueError('neighbor_radius must be one or two.')
        if local_weight < 0 or global_weight < 0:
            raise ValueError('local_weight and global_weight must be non-negative.')
        if local_weight == 0 and global_weight == 0:
            raise ValueError('At least one correlation term must be enabled.')
        if texture_temperature <= 0:
            raise ValueError('texture_temperature must be positive.')
        if not 0 <= texture_floor <= 1:
            raise ValueError('texture_floor must be in [0, 1].')
        if not 0 <= lr_prior_weight <= 1:
            raise ValueError('lr_prior_weight must be in [0, 1].')

        self.loss_weight = float(loss_weight)
        self.patch_size = int(patch_size)
        self.downsample = int(downsample)
        self.max_grid_size = int(max_grid_size)
        self.neighbor_radius = int(neighbor_radius)
        self.local_weight = float(local_weight)
        self.global_weight = float(global_weight)
        self.texture_temperature = float(texture_temperature)
        self.texture_floor = float(texture_floor)
        self.lr_prior_weight = float(lr_prior_weight)
        self.eps = float(eps)

        self.last_local_loss = None
        self.last_global_loss = None
        self.last_gate_mean = None

    def _descriptor(self, luma, downsample=None):
        factor = self.downsample if downsample is None else int(downsample)
        if factor > 1:
            # ceil_mode retains border information for non-divisible crops.
            luma = F.avg_pool2d(luma, factor, factor, ceil_mode=True)
        padding = self.patch_size // 2
        padded = F.pad(luma, (padding,) * 4, mode='reflect')
        patches = F.unfold(padded, kernel_size=self.patch_size)
        height, width = luma.shape[-2:]
        patches = patches.view(luma.shape[0], -1, height, width)
        patches = patches - patches.mean(dim=1, keepdim=True)
        return F.normalize(patches, dim=1, eps=self.eps)

    def _texture_gate(self, target_luma, output_size):
        gx = F.pad(target_luma[:, :, :, 1:] - target_luma[:, :, :, :-1],
                   (0, 1, 0, 0))
        gy = F.pad(target_luma[:, :, 1:, :] - target_luma[:, :, :-1, :],
                   (0, 0, 0, 1))
        gradient = gx.abs() + gy.abs()
        high = _haar_high_energy(target_luma)
        high = F.interpolate(high, target_luma.shape[-2:], mode='bilinear',
                             align_corners=False)
        energy = gradient + high
        energy = F.adaptive_avg_pool2d(energy, output_size)
        # Per-image normalization avoids a fixed image-range-dependent cutoff.
        normalizer = energy.mean(dim=(-2, -1), keepdim=True).clamp_min(self.eps)
        gate = 1.0 - torch.exp(-energy / (normalizer * self.texture_temperature))
        if self.texture_floor:
            gate = self.texture_floor + (1.0 - self.texture_floor) * gate
        return gate.detach()

    @staticmethod
    def _paired_slices(height, width, dy, dx):
        if dy >= 0:
            y_a, y_b = slice(0, height - dy), slice(dy, height)
        else:
            y_a, y_b = slice(-dy, height), slice(0, height + dy)
        if dx >= 0:
            x_a, x_b = slice(0, width - dx), slice(dx, width)
        else:
            x_a, x_b = slice(-dx, width), slice(0, width + dx)
        return y_a, x_a, y_b, x_b

    def _local_correlation_loss(self, pred_desc, target_desc, gate):
        offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
        if self.neighbor_radius == 2:
            offsets.extend(((0, 2), (2, 0), (2, 2), (2, -2)))
        height, width = pred_desc.shape[-2:]
        numerator = pred_desc.new_zeros(())
        denominator = pred_desc.new_zeros(())
        for dy, dx in offsets:
            y_a, x_a, y_b, x_b = self._paired_slices(height, width, dy, dx)
            pred_corr = (pred_desc[:, :, y_a, x_a] *
                         pred_desc[:, :, y_b, x_b]).sum(dim=1, keepdim=True)
            target_corr = (target_desc[:, :, y_a, x_a] *
                           target_desc[:, :, y_b, x_b]).sum(dim=1, keepdim=True)
            pair_gate = 0.5 * (gate[:, :, y_a, x_a] + gate[:, :, y_b, x_b])
            numerator = numerator + ((pred_corr - target_corr).abs() * pair_gate).sum()
            denominator = denominator + pair_gate.sum()
        return numerator / denominator.clamp_min(self.eps)

    def _global_correlation_loss(self, pred_desc, target_desc, gate, lq_luma):
        height = min(self.max_grid_size, pred_desc.shape[-2])
        width = min(self.max_grid_size, pred_desc.shape[-1])
        grid_size = (height, width)

        def tokens(descriptor):
            descriptor = F.adaptive_avg_pool2d(descriptor, grid_size)
            descriptor = F.normalize(descriptor, dim=1, eps=self.eps)
            return descriptor.flatten(2).transpose(1, 2)

        pred_tokens = tokens(pred_desc)
        target_tokens = tokens(target_desc)
        scale = math.sqrt(max(1, pred_tokens.shape[-1]))
        pred_corr = torch.bmm(pred_tokens, pred_tokens.transpose(1, 2)) / scale
        target_corr = torch.bmm(target_tokens, target_tokens.transpose(1, 2)) / scale

        if lq_luma is not None and self.lr_prior_weight > 0:
            lq_desc = self._descriptor(lq_luma, downsample=1)
            lq_tokens = tokens(lq_desc)
            lq_corr = torch.bmm(lq_tokens, lq_tokens.transpose(1, 2)) / scale
            target_corr = ((1.0 - self.lr_prior_weight) * target_corr +
                           self.lr_prior_weight * lq_corr.detach())

        gate_tokens = F.adaptive_avg_pool2d(gate, grid_size).flatten(2).squeeze(1)
        # The gate is detached, so sqrt(0)'s derivative is irrelevant here.
        # Do not add eps inside sqrt: doing so would accidentally assign a
        # non-zero weight to pairs from a perfectly flat target.
        pair_gate = torch.sqrt((
            gate_tokens.unsqueeze(2) * gate_tokens.unsqueeze(1)
        ).clamp_min(0.0))
        diagonal = torch.eye(
            pair_gate.shape[-1], device=pair_gate.device,
            dtype=torch.bool).unsqueeze(0)
        pair_gate = pair_gate.masked_fill(diagonal, 0.0)
        difference = (pred_corr - target_corr).abs()
        return ((difference * pair_gate).sum() /
                pair_gate.sum().clamp_min(self.eps))

    def forward(self, pred, target, lq=None, **kwargs):
        if pred.shape != target.shape:
            raise ValueError(
                f'pred and target must match, got {tuple(pred.shape)} and '
                f'{tuple(target.shape)}.')
        # Correlations and normalization are more stable in float32 under AMP.
        pred_luma = _to_luma(pred).float()
        target_luma = _to_luma(target).float()
        lq_luma = _to_luma(lq).float() if lq is not None else None
        pred_desc = self._descriptor(pred_luma)
        target_desc = self._descriptor(target_luma).detach()
        gate = self._texture_gate(target_luma, pred_desc.shape[-2:])

        zero = pred_desc.new_zeros(())
        local_loss = (self._local_correlation_loss(pred_desc, target_desc, gate)
                      if self.local_weight else zero)
        global_loss = (self._global_correlation_loss(
            pred_desc, target_desc, gate, lq_luma)
                       if self.global_weight else zero)
        self.last_local_loss = local_loss.detach()
        self.last_global_loss = global_loss.detach()
        self.last_gate_mean = gate.mean().detach()
        return self.loss_weight * (
            self.local_weight * local_loss + self.global_weight * global_loss)

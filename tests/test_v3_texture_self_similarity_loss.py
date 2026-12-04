import torch

from basicsr.losses.texture_self_similarity_loss import (
    TextureSelfSimilarityLoss)
from basicsr.utils.registry import LOSS_REGISTRY


def _checkerboard(size=64, period=4):
    rows = torch.arange(size).view(size, 1)
    cols = torch.arange(size).view(1, size)
    pattern = (((rows // period) + (cols // period)) % 2).float()
    return pattern.view(1, 1, size, size).repeat(1, 3, 1, 1)


def test_registered_and_identical_input_is_zero():
    assert LOSS_REGISTRY.get('TextureSelfSimilarityLoss') is TextureSelfSimilarityLoss
    loss_fn = TextureSelfSimilarityLoss(downsample=2, max_grid_size=8)
    target = _checkerboard()
    loss = loss_fn(target, target)
    assert loss.item() < 1e-8


def test_broken_repetition_increases_correlation_loss():
    loss_fn = TextureSelfSimilarityLoss(downsample=2, max_grid_size=8)
    target = _checkerboard()
    mildly_broken = target.clone()
    mildly_broken[:, :, 16:32, 16:32] = 1.0 - mildly_broken[:, :, 16:32, 16:32]
    strongly_broken = target.clone()
    generator = torch.Generator().manual_seed(7)
    strongly_broken[:, :, 8:48, 8:48] = torch.rand(
        (1, 3, 40, 40), generator=generator)
    mild_loss = loss_fn(mildly_broken, target)
    strong_loss = loss_fn(strongly_broken, target)
    assert mild_loss.item() > 0
    assert strong_loss.item() > mild_loss.item()


def test_flat_regions_are_suppressed_by_texture_gate():
    loss_fn = TextureSelfSimilarityLoss(downsample=2, max_grid_size=8)
    flat = torch.full((1, 3, 64, 64), 0.5)
    texture = _checkerboard()
    generator = torch.Generator().manual_seed(11)
    perturbation = torch.zeros_like(flat)
    perturbation[:, :, 16:48, 16:48] = 0.2 * torch.rand(
        (1, 3, 32, 32), generator=generator)
    flat_loss = loss_fn((flat + perturbation).clamp(0, 1), flat)
    texture_loss = loss_fn((texture + perturbation).clamp(0, 1), texture)
    assert flat_loss.item() < 1e-8
    assert texture_loss.item() > flat_loss.item() + 1e-5


def test_gradient_is_finite_on_cpu_and_lr_prior_is_supported():
    loss_fn = TextureSelfSimilarityLoss(
        downsample=2, max_grid_size=8, lr_prior_weight=0.1)
    target = _checkerboard()
    generator = torch.Generator().manual_seed(13)
    noise = 0.03 * torch.rand(target.shape, generator=generator)
    pred = (target * 0.9 + noise).requires_grad_(True)
    lq = torch.nn.functional.interpolate(
        target, scale_factor=0.25, mode='bicubic', align_corners=False)
    loss = loss_fn(pred, target, lq=lq)
    loss.backward()
    assert torch.isfinite(loss)
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert pred.grad.abs().sum().item() > 0


def test_default_memory_path_accepts_192_crop_batch():
    # A small batch is enough to exercise the exact bounded-grid path used by
    # batch-32 training without making the unit test unnecessarily expensive.
    loss_fn = TextureSelfSimilarityLoss()
    target = torch.rand(2, 3, 192, 192)
    pred = (target + 0.01 * torch.randn_like(target)).clamp(0, 1)
    loss = loss_fn(pred, target)
    assert torch.isfinite(loss)

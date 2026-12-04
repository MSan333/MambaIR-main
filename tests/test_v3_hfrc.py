"""Regression tests for the optional v3 shared large-kernel HF branch."""

import torch

from basicsr.archs.modules.error_conditioned_wavelet import (
    ErrorConditionedHFResidualCorrection, _dwt)


def _activate(module):
    """Move zero-initialized residual projections away from identity."""
    with torch.no_grad():
        module.correction.weight.normal_(std=1e-2)
        module.correction.bias.normal_(std=1e-3)
        if module.use_shared_large_kernel:
            module.shared_large_kernel.expand.weight.normal_(std=1e-2)
            module.shared_large_kernel.expand.bias.normal_(std=1e-3)


def test_v21_api_and_checkpoint_output_are_preserved():
    torch.manual_seed(3)
    v21 = ErrorConditionedHFResidualCorrection(48)
    _activate(v21)
    v3 = ErrorConditionedHFResidualCorrection(
        48, use_shared_large_kernel=True,
        large_kernel_ratio=0.25, large_kernel_size=13)

    incompatible = v3.load_state_dict(v21.state_dict(), strict=False)
    assert not incompatible.unexpected_keys
    assert incompatible.missing_keys
    assert all(key.startswith('shared_large_kernel.')
               for key in incompatible.missing_keys)

    x = torch.randn(2, 48, 16, 16)
    with torch.no_grad():
        expected = v21(x)
        actual = v3(x)
    # The new branch ends in a zero projection, hence a v2.1 checkpoint has
    # exactly the same function before v3 fine-tuning.
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_large_kernel_branch_preserves_ll_and_odd_shape():
    torch.manual_seed(5)
    module = ErrorConditionedHFResidualCorrection(
        24, use_shared_large_kernel=True,
        large_kernel_ratio=0.25, large_kernel_size=13)
    _activate(module)
    x = torch.randn(1, 24, 15, 17)
    output = x + module(x)
    assert output.shape == x.shape

    # Use an even input for an exact Haar LL comparison (odd inputs are
    # reflect-padded internally and cropped after reconstruction).
    even = torch.randn(1, 24, 16, 18)
    corrected = even + module(even)
    input_ll = _dwt(even)[0]
    corrected_ll = _dwt(corrected)[0]
    torch.testing.assert_close(corrected_ll, input_ll, rtol=1e-5, atol=1e-5)


def test_large_kernel_branch_has_gradients_and_small_parameter_cost():
    torch.manual_seed(7)
    baseline = ErrorConditionedHFResidualCorrection(48)
    enhanced = ErrorConditionedHFResidualCorrection(
        48, use_shared_large_kernel=True,
        large_kernel_ratio=0.25, large_kernel_size=13)
    _activate(enhanced)
    x = torch.randn(2, 48, 16, 16, requires_grad=True)
    enhanced(x).square().mean().backward()

    branch_gradient = sum(
        parameter.grad.abs().sum().item()
        for parameter in enhanced.shared_large_kernel.parameters()
        if parameter.grad is not None)
    assert branch_gradient > 0
    assert x.grad is not None and torch.isfinite(x.grad).all()

    baseline_params = sum(p.numel() for p in baseline.parameters())
    enhanced_params = sum(p.numel() for p in enhanced.parameters())
    added_params = enhanced_params - baseline_params
    # At dim=48 this is below 4K parameters per insertion point, or below 1%
    # of the complete ~0.85M-parameter v2.1 model for two stages.
    assert 0 < added_params < 4_000, added_params


def test_invalid_large_kernel_configuration_is_rejected():
    for kwargs in (
            {'large_kernel_ratio': 0},
            {'large_kernel_ratio': 1.1},
            {'large_kernel_size': 12}):
        try:
            ErrorConditionedHFResidualCorrection(
                48, use_shared_large_kernel=True, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f'configuration should fail: {kwargs}')

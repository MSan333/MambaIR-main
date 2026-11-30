"""GPU component checks for the three texture-generalization innovations."""
import torch

from basicsr.archs.mambairv2light_arch import MambaIRv2Light
from basicsr.archs.modules.error_conditioned_wavelet import (
    ErrorConditionedHFResidualCorrection)
from basicsr.archs.modules.translation_consistent_scan import TranslationConsistentASSM
from basicsr.archs.texture_generalization_mambair_arch import (
    TextureGeneralizationMambaIR)
from basicsr.data.texture_preserving_frequency_dataset import (
    haar_dwt, haar_iwt, phase_preserving_band_mix)


def network_kwargs():
    return dict(
        upscale=4, in_chans=3, img_size=16, img_range=1., embed_dim=48,
        d_state=8, depths=[1, 1, 1, 1], num_heads=[4, 4, 4, 4],
        window_size=16, inner_rank=32, num_tokens=64,
        convffn_kernel_size=5, mlp_ratio=1.0,
        upsampler='pixelshuffledirect', resi_connection='1conv')


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required because selective_scan is CUDA-only.')
    device = torch.device('cuda')
    torch.manual_seed(7)

    image = torch.rand(3, 64, 64, device=device)
    bands = haar_dwt(image)
    reconstructed = haar_iwt(*bands)
    inverse_error = (reconstructed - image).abs().max().item()
    assert inverse_error < 1e-5, inverse_error

    source, donor = bands[1], haar_dwt(torch.rand_like(image))[1]
    mask = torch.rand(1, 32, 32, device=device).clamp_min(0.05)
    mixed = phase_preserving_band_mix(source, donor, mask, 0.35,
                                      0.85, 1.15, 1.08)
    nonzero = source.abs() > 1e-7
    assert torch.equal(torch.sign(source[nonzero]), torch.sign(mixed[nonzero]))

    hfrc = ErrorConditionedHFResidualCorrection(48).to(device)
    feature = torch.randn(2, 48, 16, 16, device=device, requires_grad=True)
    residual = hfrc(feature)
    assert residual.abs().max().item() < 1e-6

    scan = TranslationConsistentASSM(
        dim=48, d_state=8, input_resolution=(16, 16), num_tokens=64,
        inner_rank=32, mlp_ratio=1.0, block_size=16,
        prompt_scale=0.1, bidirectional=True).to(device).eval()
    token = torch.nn.Embedding(32, 8).to(device)
    tokens = torch.randn(1, 256, 48, device=device)
    with torch.no_grad():
        scan_a = scan(tokens, (16, 16), token)
        scan_b = scan(tokens, (16, 16), token)
    deterministic_error = (scan_a - scan_b).abs().max().item()
    assert deterministic_error == 0.0, deterministic_error

    torch.manual_seed(17)
    baseline = MambaIRv2Light(**network_kwargs()).to(device).eval()
    torch.manual_seed(17)
    fallback = TextureGeneralizationMambaIR(
        **network_kwargs(), use_tc_lss=False, use_ec_hfrc=False).to(device).eval()
    test_input = torch.rand(1, 3, 16, 16, device=device)
    with torch.no_grad():
        torch.manual_seed(29)
        baseline_output = baseline(test_input)
        torch.manual_seed(29)
        fallback_output = fallback(test_input)
    fallback_error = (baseline_output - fallback_output).abs().max().item()
    assert fallback_error == 0.0, fallback_error

    full = TextureGeneralizationMambaIR(
        **network_kwargs(), use_tc_lss=True, tc_deploy_ratio=0.5,
        tc_block_size=16, tc_bidirectional=True,
        use_ec_hfrc=True).to(device).train()
    output = full(test_input)
    loss = output.mean() + 0.002 * full.get_scan_consistency_loss()
    loss.backward()
    topology_gradient = sum(
        parameter.grad.abs().sum().item()
        for name, parameter in full.named_parameters()
        if 'topology_router' in name and parameter.grad is not None)
    correction_gradient = full.hf_residual_correction.correction.weight.grad.abs().sum().item()
    assert topology_gradient > 0, topology_gradient
    assert correction_gradient > 0, correction_gradient
    assert output.shape == (1, 3, 64, 64), output.shape

    baseline_params = sum(parameter.numel() for parameter in baseline.parameters())
    full_params = sum(parameter.numel() for parameter in full.parameters())
    overhead = (full_params / baseline_params - 1.0) * 100
    assert overhead < 10.0, overhead
    print(f'PASS inverse_error={inverse_error:.3e}')
    print(f'PASS phase_sign_preserved=True')
    print(f'PASS eval_deterministic_error={deterministic_error:.3e}')
    print(f'PASS fallback_error={fallback_error:.3e}')
    print(f'PASS topology_gradient={topology_gradient:.3e}')
    print(f'PASS correction_gradient={correction_gradient:.3e}')
    print(f'PASS params={full_params:,} overhead={overhead:.2f}%')


if __name__ == '__main__':
    main()

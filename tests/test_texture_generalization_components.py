"""GPU component checks for the three texture-generalization innovations."""
import os
import tempfile

import torch
import torch.nn.functional as F

from basicsr.archs.mambairv2light_arch import MambaIRv2Light
from basicsr.archs.modules.error_conditioned_wavelet import (
    ErrorConditionedHFResidualCorrection)
from basicsr.archs.modules.translation_consistent_scan import TranslationConsistentASSM
from basicsr.archs.texture_generalization_mambair_arch import (
    TextureGeneralizationMambaIR)
from basicsr.data.texture_preserving_frequency_dataset import (
    haar_dwt, haar_iwt, phase_preserving_band_mix)
from basicsr.models.mambairv2light_model import MambaIRv2LightModel
from basicsr.utils.misc import check_resume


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

    # Regression for the v2 LayerNorm-blind descriptor: the direct channel
    # mean is ~0, while per-channel directional energy must remain non-zero.
    normalized = F.layer_norm(tokens, (48,))
    direct_mean = normalized.mean(dim=-1).abs().max().item()
    descriptor = scan._descriptors(
        normalized.transpose(1, 2).reshape(1, 48, 16, 16))
    assert direct_mean < 1e-5, direct_mean
    assert descriptor.abs().mean().item() > 1e-3, descriptor.abs().mean().item()

    train_scan = TranslationConsistentASSM(
        dim=48, d_state=8, input_resolution=(32, 32), num_tokens=64,
        inner_rank=32, mlp_ratio=1.0, block_size=16,
        prompt_scale=0.1, bidirectional=True).to(device).train()
    train_tokens = torch.randn(
        2, 32 * 32, 48, device=device, requires_grad=True)
    train_output = train_scan(train_tokens, (32, 32), token)
    route_loss = (train_scan.last_consistency_loss +
                  0.1 * train_scan.last_balance_loss)
    (train_output.mean() + route_loss).backward()
    assert train_scan.last_consistency_loss.item() > 0
    assert torch.isfinite(train_scan.last_balance_loss)
    assert train_scan.topology_router[-1].weight.grad.abs().sum().item() > 0
    reverse_gradient = sum(
        value.grad.abs().sum().item()
        for value in train_scan.reverse_selective_scan.parameters()
        if value.grad is not None)
    assert reverse_gradient > 0, reverse_gradient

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
    consistency, balance = full.get_scan_auxiliary_losses()
    loss = output.mean() + 0.002 * consistency + 0.0002 * balance
    loss.backward()
    topology_gradient = sum(
        parameter.grad.abs().sum().item()
        for name, parameter in full.named_parameters()
        if 'topology_router' in name and parameter.grad is not None)
    correction_gradient = sum(
        module.correction.weight.grad.abs().sum().item()
        for module in full.hf_residual_corrections.values())
    assert topology_gradient > 0, topology_gradient
    assert correction_gradient > 0, correction_gradient
    assert output.shape == (1, 3, 64, 64), output.shape

    parameter_kwargs = network_kwargs()
    parameter_kwargs['depths'] = [5, 5, 5, 5]
    baseline_for_params = MambaIRv2Light(**parameter_kwargs)
    full_for_params = TextureGeneralizationMambaIR(
        **parameter_kwargs, use_tc_lss=True, tc_deploy_ratio=0.5,
        tc_block_size=16, tc_bidirectional=True, use_ec_hfrc=True,
        hfrc_stages=[2, 4])
    baseline_params = sum(
        parameter.numel() for parameter in baseline_for_params.parameters())
    full_params = sum(
        parameter.numel() for parameter in full_for_params.parameters())
    overhead = (full_params / baseline_params - 1.0) * 100
    assert overhead < 8.0, overhead

    # Verify DataLoader default_collate works when a batch mixes TPFR-augmented
    # and unaugmented samples (regression check for KeyError: 'tpfr_strength').
    from torch.utils.data._utils.collate import default_collate
    mixed_batch = [
        {'lq': torch.rand(3, 48, 48), 'gt': torch.rand(3, 192, 192),
         'lq_path': 'a', 'gt_path': 'a', 'tpfr_strength': torch.tensor(0.0)},
        {'lq': torch.rand(3, 48, 48), 'gt': torch.rand(3, 192, 192),
         'lq_path': 'b', 'gt_path': 'b', 'tpfr_strength': torch.tensor(0.2)},
    ]
    collated = default_collate(mixed_batch)
    assert collated['tpfr_strength'].shape == (2,), collated['tpfr_strength'].shape

    # PSNR and SSIM improvements must never overwrite the same checkpoint.
    with tempfile.TemporaryDirectory() as temporary:
        policy_model = object.__new__(MambaIRv2LightModel)
        policy_model.is_train = True
        policy_model.opt = {'path': {'training_states': temporary}}
        policy_model.net_g = object()
        policy_model.best_metric_results = {
            'validation': {
                'psnr': {'better': 'higher', 'val': 30.0, 'iter': 1},
                'ssim': {'better': 'higher', 'val': 0.8, 'iter': 1}}}
        saved_names = []
        policy_model.save_network = lambda *args, **kwargs: saved_names.append(args[2])
        policy_model._update_best_metric_result('validation', 'psnr', 30.1, 2)
        policy_model._update_best_metric_result('validation', 'ssim', 0.81, 3)
        assert saved_names == ['best', 'best_ssim'], saved_names
        assert os.path.isfile(os.path.join(temporary, 'best_metrics.pth'))

        models = os.path.join(temporary, 'models')
        os.makedirs(models)
        latest = os.path.join(models, 'net_g_latest.pth')
        open(latest, 'wb').close()
        resume_opt = {
            'path': {'resume_state': 'latest.state', 'models': models,
                     'pretrain_network_g': None},
            'network_g': {}}
        check_resume(resume_opt, 5000)
        assert resume_opt['path']['pretrain_network_g'] == latest
    print(f'PASS inverse_error={inverse_error:.3e}')
    print(f'PASS phase_sign_preserved=True')
    print(f'PASS eval_deterministic_error={deterministic_error:.3e}')
    print(f'PASS layernorm_mean={direct_mean:.3e} descriptor_active=True')
    print(f'PASS js={train_scan.last_consistency_loss.item():.3e} '
          f'balance={train_scan.last_balance_loss.item():.3e}')
    print(f'PASS reverse_gradient={reverse_gradient:.3e}')
    print(f'PASS fallback_error={fallback_error:.3e}')
    print(f'PASS topology_gradient={topology_gradient:.3e}')
    print(f'PASS correction_gradient={correction_gradient:.3e}')
    print(f'PASS params={full_params:,} overhead={overhead:.2f}%')
    print('PASS checkpoint_policy=psnr_primary,ssim_separate,latest_resume')


if __name__ == '__main__':
    main()

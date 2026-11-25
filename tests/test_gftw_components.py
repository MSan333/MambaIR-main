"""Focused integration checks for GFTW-MambaIR.

Run from the repository root with the project's Python environment.
"""
import torch

from basicsr.archs.gftw_mambair_arch import GFTWMambaIR
from basicsr.archs.mambairv2light_arch import MambaIRv2Light
from basicsr.archs.modules.residual_wavelet_branch import LossPreservingResidualWaveletBranch
from basicsr.archs.modules.wavelet_utils import HaarDWT2D, HaarIWT2D


COMMON = dict(
    upscale=4,
    in_chans=3,
    img_size=32,
    img_range=1.,
    embed_dim=48,
    d_state=8,
    depths=[1, 1, 1, 1],
    num_heads=[4, 4, 4, 4],
    window_size=16,
    inner_rank=32,
    num_tokens=64,
    convffn_kernel_size=5,
    mlp_ratio=1.,
    upsampler='pixelshuffledirect',
    resi_connection='1conv')


def check_wavelet_identity(device):
    x = torch.randn(2, 48, 32, 48, device=device)
    dwt, iwt = HaarDWT2D().to(device), HaarIWT2D().to(device)
    reconstructed = iwt(*dwt(x))
    transform_error = (reconstructed - x).abs().max().item()
    branch = LossPreservingResidualWaveletBranch(48).to(device)
    residual_error = branch(x).abs().max().item()
    assert transform_error < 1e-5, transform_error
    assert residual_error < 1e-5, residual_error
    print(f'wavelet_identity_max_error={transform_error:.3e}')
    print(f'zero_init_branch_max_residual={residual_error:.3e}')


def check_strict_fallback(device):
    torch.manual_seed(7)
    baseline = MambaIRv2Light(**COMMON).to(device).eval()
    candidate = GFTWMambaIR(
        **COMMON, use_ftg=False, use_lrwb=False).to(device).eval()
    candidate.load_state_dict(baseline.state_dict(), strict=True)
    x = torch.rand(1, 3, 32, 32, device=device)
    torch.manual_seed(11)
    expected = baseline(x)
    torch.manual_seed(11)
    actual = candidate(x)
    error = (expected - actual).abs().max().item()
    assert error == 0.0, error
    print(f'strict_fallback_max_error={error:.3e}')


def check_full_backward(device):
    model = GFTWMambaIR(
        **COMMON, use_ftg=True, use_lrwb=True,
        topology_block_size=16).to(device).train()
    x = torch.rand(1, 3, 32, 32, device=device)
    target = torch.rand(1, 3, 128, 128, device=device)
    output = model(x)
    loss = torch.nn.functional.l1_loss(output, target)
    loss.backward()
    router_grads = [parameter.grad for name, parameter in model.named_parameters()
                    if 'topology_router' in name]
    assert output.shape == target.shape, output.shape
    assert router_grads and all(grad is not None for grad in router_grads)
    assert all(torch.isfinite(grad).all() for grad in router_grads)
    grad_norm = sum(grad.abs().sum().item() for grad in router_grads)
    assert grad_norm > 0, grad_norm
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f'full_model_output={tuple(output.shape)} loss={loss.item():.6f}')
    print(f'topology_router_grad_l1={grad_norm:.3e} parameters={parameters}')


if __name__ == '__main__':
    selected_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    check_wavelet_identity(selected_device)
    check_strict_fallback(selected_device)
    check_full_backward(selected_device)
    print('ALL_GFTW_COMPONENT_CHECKS_PASSED')

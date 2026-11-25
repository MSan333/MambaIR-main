"""Generalization-focused topology-wavelet MambaIR for classical SR."""
import torch

from basicsr.archs.mambairv2light_arch import MambaIRv2Light
from basicsr.archs.modules.frequency_topology_scan import FrequencyTopologyASSM
from basicsr.archs.modules.residual_wavelet_branch import LossPreservingResidualWaveletBranch
from basicsr.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register()
class GFTWMambaIR(MambaIRv2Light):
    """MambaIRv2-light with two independently switchable architecture changes.

    Frequency-domain style randomization is implemented by the training dataset,
    so it remains completely absent during validation and inference.
    """

    def __init__(self, *args, use_ftg=True, topology_block_size=16,
                 topology_prompt_scale=0.1, use_lrwb=True,
                 wavelet_kernel_size=3, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_ftg = use_ftg
        self.use_lrwb = use_lrwb

        if use_ftg:
            for stage in self.layers:
                for layer in stage.residual_group.layers:
                    old = layer.assm
                    layer.assm = FrequencyTopologyASSM(
                        dim=old.dim,
                        d_state=old.d_state,
                        input_resolution=old.input_resolution,
                        num_tokens=old.num_tokens,
                        inner_rank=old.inner_rank,
                        mlp_ratio=old.expand,
                        topology_block_size=topology_block_size,
                        topology_prompt_scale=topology_prompt_scale)

        if use_lrwb:
            self.wavelet_branch = LossPreservingResidualWaveletBranch(
                self.embed_dim, kernel_size=wavelet_kernel_size)

    def forward_features(self, x, params):
        features = super().forward_features(x, params)
        if self.use_lrwb:
            features = features + self.wavelet_branch(features)
        return features

"""MambaIRv2-light with the three v2 texture-generalization innovations."""
import math

import torch

from basicsr.archs.mambairv2light_arch import MambaIRv2Light
from basicsr.archs.modules.error_conditioned_wavelet import (
    ErrorConditionedHFResidualCorrection)
from basicsr.archs.modules.translation_consistent_scan import (
    TranslationConsistentASSM)
from basicsr.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register()
class TextureGeneralizationMambaIR(MambaIRv2Light):
    """Generalization-focused architecture with independently switchable parts."""

    def __init__(self, *args, use_tc_lss=True, tc_deploy_ratio=0.5,
                 tc_block_size=16, tc_prompt_scale=0.1,
                 tc_bidirectional=True, use_ec_hfrc=True,
                 hfrc_gate_bias=-1.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_tc_lss = bool(use_tc_lss)
        self.use_ec_hfrc = bool(use_ec_hfrc)

        all_layers = [layer for stage in self.layers
                      for layer in stage.residual_group.layers]
        self.tc_layer_count = 0
        if self.use_tc_lss:
            replace_count = max(1, math.ceil(len(all_layers) * tc_deploy_ratio))
            for layer in all_layers[-replace_count:]:
                old = layer.assm
                layer.assm = TranslationConsistentASSM(
                    dim=old.dim,
                    d_state=old.d_state,
                    input_resolution=old.input_resolution,
                    num_tokens=old.num_tokens,
                    inner_rank=old.inner_rank,
                    mlp_ratio=old.expand,
                    block_size=tc_block_size,
                    prompt_scale=tc_prompt_scale,
                    bidirectional=tc_bidirectional)
                self.tc_layer_count += 1

        if self.use_ec_hfrc:
            self.hf_residual_correction = ErrorConditionedHFResidualCorrection(
                self.embed_dim, gate_bias=hfrc_gate_bias)

    def forward_features(self, x, params):
        features = super().forward_features(x, params)
        if self.use_ec_hfrc:
            features = features + self.hf_residual_correction(features)
        return features

    def get_scan_consistency_loss(self):
        losses = []
        for module in self.modules():
            if isinstance(module, TranslationConsistentASSM):
                if module.last_consistency_loss is not None:
                    losses.append(module.last_consistency_loss)
        if not losses:
            return next(self.parameters()).new_zeros(())
        return torch.stack(losses).mean()

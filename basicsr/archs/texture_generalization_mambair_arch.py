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
                 tc_bidirectional=True, tc_topology_temperature=1.0,
                 use_ec_hfrc=True, hfrc_stages=(2, 4),
                 hfrc_gate_bias=-1.5,
                 hfrc_use_shared_large_kernel=False,
                 hfrc_large_kernel_ratio=0.25,
                 hfrc_large_kernel_size=13, **kwargs):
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
                    bidirectional=tc_bidirectional,
                    topology_temperature=tc_topology_temperature)
                self.tc_layer_count += 1

        if self.use_ec_hfrc:
            self.hfrc_stages = tuple(sorted(set(int(v) for v in hfrc_stages)))
            invalid = [stage for stage in self.hfrc_stages
                       if stage < 1 or stage > self.num_layers]
            if invalid:
                raise ValueError(
                    f'HFRC stages {invalid} outside 1..{self.num_layers}.')
            self.hf_residual_corrections = torch.nn.ModuleDict({
                str(stage): ErrorConditionedHFResidualCorrection(
                    self.embed_dim, gate_bias=hfrc_gate_bias,
                    use_shared_large_kernel=hfrc_use_shared_large_kernel,
                    large_kernel_ratio=hfrc_large_kernel_ratio,
                    large_kernel_size=hfrc_large_kernel_size)
                for stage in self.hfrc_stages
            })
        else:
            self.hfrc_stages = ()

    def forward_features(self, x, params):
        x_size = (x.shape[2], x.shape[3])
        tokens = self.patch_embed(x)
        if self.ape:
            tokens = tokens + self.absolute_pos_embed

        for stage_index, layer in enumerate(self.layers, start=1):
            tokens = layer(tokens, x_size, params)
            if self.use_ec_hfrc and stage_index in self.hfrc_stages:
                if stage_index < self.num_layers:
                    features = self.patch_unembed(tokens, x_size)
                    correction = self.hf_residual_corrections[str(stage_index)]
                    features = features + correction(features)
                    # Exact inverse of patch_unembed.  Do not call patch_embed
                    # here because its LayerNorm would break zero-init identity.
                    tokens = features.flatten(2).transpose(1, 2)

        tokens = self.norm(tokens)
        features = self.patch_unembed(tokens, x_size)
        if self.use_ec_hfrc and self.num_layers in self.hfrc_stages:
            correction = self.hf_residual_corrections[str(self.num_layers)]
            features = features + correction(features)
        return features

    def get_scan_auxiliary_losses(self):
        consistency_losses = []
        balance_losses = []
        for module in self.modules():
            if isinstance(module, TranslationConsistentASSM):
                if module.last_consistency_loss is not None:
                    consistency_losses.append(module.last_consistency_loss)
                if module.last_balance_loss is not None:
                    balance_losses.append(module.last_balance_loss)
        zero = next(self.parameters()).new_zeros(())
        consistency = (torch.stack(consistency_losses).mean()
                       if consistency_losses else zero)
        balance = (torch.stack(balance_losses).mean()
                   if balance_losses else zero)
        return consistency, balance

    def get_scan_routing_losses(self):
        """Return v3 confident-routing objectives without breaking v2 APIs."""
        conditional_entropies = []
        confidences = []
        for module in self.modules():
            if not isinstance(module, TranslationConsistentASSM):
                continue
            if module.last_conditional_entropy_loss is not None:
                conditional_entropies.append(
                    module.last_conditional_entropy_loss)
            if module.last_confidence_loss is not None:
                confidences.append(module.last_confidence_loss)
        zero = next(self.parameters()).new_zeros(())
        conditional_entropy = (
            torch.stack(conditional_entropies).mean()
            if conditional_entropies else zero)
        confidence = (torch.stack(confidences).mean()
                      if confidences else zero)
        return conditional_entropy, confidence

    def get_scan_diagnostics(self):
        """Aggregate detached routing diagnostics for logging and acceptance."""
        modules = [module for module in self.modules()
                   if isinstance(module, TranslationConsistentASSM)]
        zero = next(self.parameters()).new_zeros(())

        def mean(attribute):
            values = [getattr(module, attribute) for module in modules
                      if getattr(module, attribute) is not None]
            return torch.stack(values).mean() if values else zero

        histograms = [module.last_hard_route_histogram for module in modules
                      if module.last_hard_route_histogram is not None]
        histogram = (torch.stack(histograms).mean(0) if histograms
                     else zero.new_zeros(5))
        return {
            'pmax': mean('last_route_pmax'),
            'entropy': mean('last_route_entropy'),
            'hard_agreement': mean('last_shift_hard_agreement'),
            'histogram': histogram,
        }

    def set_scan_temperature(self, temperature):
        """Set the non-persistent topology temperature in every TC-LSS layer."""
        for module in self.modules():
            if isinstance(module, TranslationConsistentASSM):
                module.set_topology_temperature(temperature)

    def get_scan_consistency_loss(self):
        """Backward-compatible accessor used by early v2 experiments."""
        return self.get_scan_auxiliary_losses()[0]

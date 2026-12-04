"""Training model for texture-generalization MambaIR."""
import math
from collections import OrderedDict

import torch
import torch.nn.functional as F

from basicsr.losses import build_loss
from basicsr.models.mambairv2light_model import MambaIRv2LightModel
from basicsr.utils.registry import MODEL_REGISTRY


def _haar_high(x):
    a = x[:, :, 0::2, 0::2]
    b = x[:, :, 0::2, 1::2]
    c = x[:, :, 1::2, 0::2]
    d = x[:, :, 1::2, 1::2]
    return torch.cat(((-a - b + c + d) * 0.5,
                      (-a + b - c + d) * 0.5,
                      (a - b - c + d) * 0.5), dim=1)


def _image_gradient(x):
    gx = F.pad(x[:, :, :, 1:] - x[:, :, :, :-1], (0, 1, 0, 0))
    gy = F.pad(x[:, :, 1:, :] - x[:, :, :-1, :], (0, 0, 0, 1))
    return gx, gy


@MODEL_REGISTRY.register()
class TextureGeneralizationModel(MambaIRv2LightModel):
    """Adds HF, gradient, and shifted-route consistency objectives."""

    def __init__(self, opt):
        train_opt = opt.get('train', {})
        self.hf_loss_weight = float(train_opt.get(
            'high_frequency_opt', {}).get('loss_weight', 0.0))
        self.gradient_loss_weight = float(train_opt.get(
            'gradient_opt', {}).get('loss_weight', 0.0))
        self.scan_consistency_weight = float(train_opt.get(
            'scan_consistency_weight', 0.0))
        self.scan_balance_weight = float(train_opt.get(
            'scan_balance_weight', 0.0))
        self.scan_conditional_entropy_weight = float(train_opt.get(
            'scan_conditional_entropy_weight', 0.0))
        self.scan_confidence_weight = float(train_opt.get(
            'scan_confidence_weight', 0.0))
        schedule = train_opt.get('auxiliary_loss_schedule', {})
        self.aux_anneal_start = int(schedule.get('start_iter', 350000))
        self.aux_anneal_end = int(schedule.get('end_iter', 450000))
        self.aux_min_scale = float(schedule.get('min_scale', 0.1))
        route_schedule = train_opt.get('topology_temperature_schedule', {})
        self.route_temperature_start = float(route_schedule.get(
            'start_temperature', 1.0))
        self.route_temperature_end = float(route_schedule.get(
            'end_temperature', self.route_temperature_start))
        self.route_temperature_start_iter = int(route_schedule.get(
            'start_iter', 0))
        self.route_temperature_end_iter = int(route_schedule.get(
            'end_iter', 1))
        texture_schedule = train_opt.get(
            'texture_self_similarity_schedule', {})
        self.texture_anneal_start = int(texture_schedule.get(
            'start_iter', 0))
        self.texture_anneal_end = int(texture_schedule.get(
            'end_iter', 1))
        self.texture_min_scale = float(texture_schedule.get(
            'min_scale', 0.0))
        texture_opt = train_opt.get('texture_self_similarity_opt')
        super().__init__(opt)
        self.cri_texture_self_similarity = (
            build_loss(texture_opt).to(self.device)
            if self.is_train and texture_opt else None)

    def _auxiliary_scale(self, current_iter):
        if current_iter <= self.aux_anneal_start:
            return 1.0
        if current_iter >= self.aux_anneal_end:
            return self.aux_min_scale
        progress = ((current_iter - self.aux_anneal_start) /
                    max(1, self.aux_anneal_end - self.aux_anneal_start))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.aux_min_scale + (1.0 - self.aux_min_scale) * cosine

    @staticmethod
    def _cosine_value(current_iter, start_iter, end_iter,
                      start_value, end_value):
        if current_iter <= start_iter:
            return float(start_value)
        if current_iter >= end_iter:
            return float(end_value)
        progress = ((current_iter - start_iter) /
                    max(1, end_iter - start_iter))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return end_value + (start_value - end_value) * cosine

    def _route_temperature(self, current_iter):
        return self._cosine_value(
            current_iter, self.route_temperature_start_iter,
            self.route_temperature_end_iter, self.route_temperature_start,
            self.route_temperature_end)

    def _texture_scale(self, current_iter):
        return self._cosine_value(
            current_iter, self.texture_anneal_start,
            self.texture_anneal_end, 1.0, self.texture_min_scale)

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        bare_net = self.get_bare_model(self.net_g)
        route_temperature = self._route_temperature(current_iter)
        if hasattr(bare_net, 'set_scan_temperature'):
            bare_net.set_scan_temperature(route_temperature)
        self.output = self.net_g(self.lq)
        auxiliary_scale = self._auxiliary_scale(current_iter)
        texture_scale = self._texture_scale(current_iter)

        l_total = self.output.new_zeros(())
        loss_dict = OrderedDict()
        if self.cri_pix:
            l_pix = self.cri_pix(self.output, self.gt)
            l_total = l_total + l_pix
            loss_dict['l_pix'] = l_pix

        if self.cri_perceptual:
            l_percep, l_style = self.cri_perceptual(self.output, self.gt)
            if l_percep is not None:
                l_total = l_total + l_percep
                loss_dict['l_percep'] = l_percep
            if l_style is not None:
                l_total = l_total + l_style
                loss_dict['l_style'] = l_style

        if self.hf_loss_weight > 0:
            l_hf = F.l1_loss(_haar_high(self.output), _haar_high(self.gt))
            l_hf = auxiliary_scale * self.hf_loss_weight * l_hf
            l_total = l_total + l_hf
            loss_dict['l_hf'] = l_hf

        if self.gradient_loss_weight > 0:
            output_gx, output_gy = _image_gradient(self.output)
            target_gx, target_gy = _image_gradient(self.gt)
            l_gradient = 0.5 * (F.l1_loss(output_gx, target_gx) +
                                F.l1_loss(output_gy, target_gy))
            l_gradient = auxiliary_scale * self.gradient_loss_weight * l_gradient
            l_total = l_total + l_gradient
            loss_dict['l_gradient'] = l_gradient

        if self.cri_texture_self_similarity is not None:
            l_texture = self.cri_texture_self_similarity(
                self.output, self.gt, lq=self.lq)
            l_texture = texture_scale * l_texture
            l_total = l_total + l_texture
            loss_dict['l_texture_selfsim'] = l_texture

        if (self.scan_consistency_weight > 0 or
                self.scan_balance_weight > 0 or
                self.scan_conditional_entropy_weight > 0 or
                self.scan_confidence_weight > 0):
            if hasattr(bare_net, 'get_scan_auxiliary_losses'):
                consistency, balance = bare_net.get_scan_auxiliary_losses()
                if self.scan_consistency_weight > 0:
                    l_scan = (auxiliary_scale * self.scan_consistency_weight *
                              consistency)
                    l_total = l_total + l_scan
                    loss_dict['l_scan_consistency'] = l_scan
                if self.scan_balance_weight > 0:
                    l_balance = (auxiliary_scale * self.scan_balance_weight *
                                 balance)
                    l_total = l_total + l_balance
                    loss_dict['l_scan_balance'] = l_balance
            if hasattr(bare_net, 'get_scan_routing_losses'):
                conditional_entropy, confidence = (
                    bare_net.get_scan_routing_losses())
                if self.scan_conditional_entropy_weight > 0:
                    l_entropy = (auxiliary_scale *
                                 self.scan_conditional_entropy_weight *
                                 conditional_entropy)
                    l_total = l_total + l_entropy
                    loss_dict['l_scan_entropy'] = l_entropy
                if self.scan_confidence_weight > 0:
                    l_confidence = (auxiliary_scale *
                                    self.scan_confidence_weight * confidence)
                    l_total = l_total + l_confidence
                    loss_dict['l_scan_confidence'] = l_confidence

        if hasattr(bare_net, 'get_scan_diagnostics'):
            diagnostics = bare_net.get_scan_diagnostics()
            loss_dict['route_pmax'] = diagnostics['pmax'].detach()
            loss_dict['route_entropy'] = diagnostics['entropy'].detach()
            loss_dict['route_hard_agreement'] = (
                diagnostics['hard_agreement'].detach())
            histogram = diagnostics['histogram'].detach()
            for route_index in range(histogram.numel()):
                loss_dict[f'route_hist_{route_index}'] = histogram[route_index]

        l_total.backward()
        self.optimizer_g.step()
        loss_dict['l_total'] = l_total
        loss_dict['aux_scale'] = self.output.new_tensor(auxiliary_scale)
        loss_dict['texture_scale'] = self.output.new_tensor(texture_scale)
        loss_dict['route_temperature'] = self.output.new_tensor(
            route_temperature)
        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

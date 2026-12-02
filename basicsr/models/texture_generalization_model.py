"""Training model for texture-generalization MambaIR."""
import math
from collections import OrderedDict

import torch
import torch.nn.functional as F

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
        schedule = train_opt.get('auxiliary_loss_schedule', {})
        self.aux_anneal_start = int(schedule.get('start_iter', 350000))
        self.aux_anneal_end = int(schedule.get('end_iter', 450000))
        self.aux_min_scale = float(schedule.get('min_scale', 0.1))
        super().__init__(opt)

    def _auxiliary_scale(self, current_iter):
        if current_iter <= self.aux_anneal_start:
            return 1.0
        if current_iter >= self.aux_anneal_end:
            return self.aux_min_scale
        progress = ((current_iter - self.aux_anneal_start) /
                    max(1, self.aux_anneal_end - self.aux_anneal_start))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.aux_min_scale + (1.0 - self.aux_min_scale) * cosine

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        self.output = self.net_g(self.lq)
        auxiliary_scale = self._auxiliary_scale(current_iter)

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

        if self.scan_consistency_weight > 0 or self.scan_balance_weight > 0:
            bare_net = self.get_bare_model(self.net_g)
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

        l_total.backward()
        self.optimizer_g.step()
        loss_dict['l_total'] = l_total
        loss_dict['aux_scale'] = self.output.new_tensor(auxiliary_scale)
        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

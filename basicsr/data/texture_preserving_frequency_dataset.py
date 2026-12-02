"""Training-only texture-preserving frequency regularization (TPFR)."""
import math
import multiprocessing as mp
import random

import numpy as np
import torch
import torch.nn.functional as F

from basicsr.data.paired_image_dataset import PairedImageDataset
from basicsr.utils.matlab_functions import imresize
from basicsr.utils.registry import DATASET_REGISTRY


def haar_dwt(image):
    """Orthonormal 2-D Haar transform for a CHW tensor."""
    a = image[:, 0::2, 0::2]
    b = image[:, 0::2, 1::2]
    c = image[:, 1::2, 0::2]
    d = image[:, 1::2, 1::2]
    return ((a + b + c + d) * 0.5,
            (-a - b + c + d) * 0.5,
            (-a + b - c + d) * 0.5,
            (a - b - c + d) * 0.5)


def haar_iwt(ll, lh, hl, hh):
    channels, height, width = ll.shape
    output = ll.new_empty(channels, height * 2, width * 2)
    output[:, 0::2, 0::2] = (ll - lh - hl + hh) * 0.5
    output[:, 0::2, 1::2] = (ll - lh + hl - hh) * 0.5
    output[:, 1::2, 0::2] = (ll + lh - hl - hh) * 0.5
    output[:, 1::2, 1::2] = (ll + lh + hl + hh) * 0.5
    return output


def _edge_protection_mask(image, temperature, floor):
    """Return a half-resolution mask that protects strong structural edges."""
    luminance = image.mean(dim=0, keepdim=True)
    gx = F.pad(luminance[:, :, 1:] - luminance[:, :, :-1], (0, 1, 0, 0))
    gy = F.pad(luminance[:, 1:, :] - luminance[:, :-1, :], (0, 0, 0, 1))
    magnitude = torch.sqrt(gx.square() + gy.square() + 1e-12)
    magnitude = F.avg_pool2d(magnitude.unsqueeze(0), 2, 2).squeeze(0)
    normalizer = magnitude.mean().clamp_min(1e-6)
    mask = torch.exp(-magnitude / (normalizer * temperature))
    return mask.clamp(min=floor, max=1.0)


def phase_preserving_band_mix(source, donor, mask, strength,
                              min_ratio, max_ratio, energy_budget):
    """Mix only positive amplitude scales, preserving coefficient signs/phase."""
    dims = (-2, -1)
    source_rms = source.square().mean(dim=dims, keepdim=True).sqrt().clamp_min(1e-6)
    donor_rms = donor.square().mean(dim=dims, keepdim=True).sqrt().clamp_min(1e-6)
    ratio = (donor_rms / source_rms).clamp(min_ratio, max_ratio)

    # Down-weight donors with very different content-frequency energy.
    similarity = torch.exp(-(donor_rms.log() - source_rms.log()).abs()).mean()
    effective_strength = float(strength) * float(similarity.detach())
    scale = 1.0 + effective_strength * mask * (ratio - 1.0)
    mixed = source * scale

    source_energy = source.square().mean().clamp_min(1e-12)
    mixed_energy = mixed.square().mean().clamp_min(1e-12)
    energy_ratio = torch.sqrt(mixed_energy / source_energy)
    if float(energy_ratio) > energy_budget:
        correction = energy_budget / float(energy_ratio)
        mixed = source + correction * (mixed - source)
    return mixed


@DATASET_REGISTRY.register()
class TexturePreservingFrequencyDataset(PairedImageDataset):
    """Paired SR dataset with conservative, curriculum-scheduled TPFR.

    LL is copied exactly.  Each directional high band is amplitude-scaled by a
    positive factor under a structure-protection mask, so spatial phase/sign is
    retained.  The LR target is regenerated from the modified HR image.
    """

    def __init__(self, opt):
        super().__init__(opt)
        aug = opt.get('tpfr', {})
        self.tpfr_enabled = bool(aug.get('enabled', True))
        self.start_probability = float(aug.get('start_probability', 0.0))
        self.max_probability = float(aug.get('max_probability', 0.15))
        self.end_probability = float(aug.get('end_probability', 0.05))
        self.warmup_iter = int(aug.get('warmup_iter', 20000))
        self.decay_start_iter = int(aug.get('decay_start_iter', 400000))
        self.total_iter = int(aug.get('total_iter', 500000))
        self.max_strength = float(aug.get('max_strength', 0.35))
        self.beta = float(aug.get('beta', 2.0))
        self.min_ratio = float(aug.get('amplitude_ratio_min', 0.85))
        self.max_ratio = float(aug.get('amplitude_ratio_max', 1.15))
        self.edge_temperature = float(aug.get('edge_temperature', 1.0))
        self.mask_floor = float(aug.get('mask_floor', 0.05))
        self.energy_budget = float(aug.get('energy_budget', 1.08))
        self._iteration = mp.Value('q', 0, lock=True)
        if self.mean is not None or self.std is not None:
            if self.tpfr_enabled and self.max_probability > 0:
                raise ValueError('TPFR must run before dataset normalization.')

    def set_iteration(self, iteration):
        """Set the shared training iteration (visible to dataloader workers)."""
        with self._iteration.get_lock():
            self._iteration.value = int(iteration)

    def _schedule(self):
        iteration = self._iteration.value
        if iteration < self.warmup_iter:
            progress = iteration / max(1, self.warmup_iter)
            probability = self.start_probability + progress * (
                self.max_probability - self.start_probability)
            strength_scale = 0.25 + 0.75 * progress
        elif iteration < self.decay_start_iter:
            probability = self.max_probability
            strength_scale = 1.0
        else:
            progress = min(1.0, (iteration - self.decay_start_iter) /
                           max(1, self.total_iter - self.decay_start_iter))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            probability = self.end_probability + cosine * (
                self.max_probability - self.end_probability)
            # Remove both augmentation frequency and magnitude at the end so
            # final low-LR fine-tuning exactly matches clean bicubic testing.
            strength_scale = cosine
        return probability, self.max_strength * strength_scale

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        sample['tpfr_strength'] = sample['gt'].new_tensor(0.0)
        if self.opt['phase'] != 'train' or not self.tpfr_enabled:
            return sample
        probability, max_strength = self._schedule()
        if probability <= 0 or random.random() >= probability:
            return sample

        num_items = len(self.paths)
        if num_items < 2:
            return sample
        current_index = index % num_items
        donor_index = random.randrange(num_items - 1)
        if donor_index >= current_index:
            donor_index += 1
        donor = PairedImageDataset.__getitem__(self, donor_index)['gt']
        target = sample['gt']
        if target.shape != donor.shape:
            raise ValueError(f'TPFR source/donor shapes differ: {target.shape}, {donor.shape}')
        if target.shape[-2] % 2 or target.shape[-1] % 2:
            raise ValueError('TPFR requires an even GT crop size.')

        ll, *target_high = haar_dwt(target)
        _, *donor_high = haar_dwt(donor)
        mask = _edge_protection_mask(target, self.edge_temperature, self.mask_floor)
        # Beta(2, 2) avoids the aggressive endpoint samples used by v1.
        strength = max_strength * float(np.random.beta(self.beta, self.beta))
        mixed_high = [
            phase_preserving_band_mix(source, style, mask, strength,
                                      self.min_ratio, self.max_ratio,
                                      self.energy_budget)
            for source, style in zip(target_high, donor_high)
        ]
        mixed_gt = haar_iwt(ll, *mixed_high).clamp_(0.0, 1.0)
        mixed_lq = imresize(mixed_gt, 1.0 / float(self.opt['scale']),
                            antialiasing=True).clamp_(0.0, 1.0)
        sample['gt'] = mixed_gt
        sample['lq'] = mixed_lq
        sample['tpfr_strength'] = target.new_tensor(strength)
        return sample

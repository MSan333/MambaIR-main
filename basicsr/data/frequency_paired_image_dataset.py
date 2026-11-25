"""Paired SR dataset with training-only frequency-domain style randomization."""
import random

import numpy as np
import torch

from basicsr.data.paired_image_dataset import PairedImageDataset
from basicsr.utils.matlab_functions import imresize
from basicsr.utils.registry import DATASET_REGISTRY


def _haar_dwt(image):
    a = image[:, 0::2, 0::2]
    b = image[:, 0::2, 1::2]
    c = image[:, 1::2, 0::2]
    d = image[:, 1::2, 1::2]
    return ((a + b + c + d) * 0.5,
            (-a - b + c + d) * 0.5,
            (-a + b - c + d) * 0.5,
            (a - b - c + d) * 0.5)


def _haar_iwt(ll, lh, hl, hh):
    channels, height, width = ll.shape
    output = ll.new_empty(channels, height * 2, width * 2)
    output[:, 0::2, 0::2] = (ll - lh - hl + hh) * 0.5
    output[:, 0::2, 1::2] = (ll - lh + hl - hh) * 0.5
    output[:, 1::2, 0::2] = (ll + lh - hl - hh) * 0.5
    output[:, 1::2, 1::2] = (ll + lh + hl + hh) * 0.5
    return output


def _mix_band(source, donor, alpha, min_ratio, max_ratio):
    dims = (-2, -1)
    source_mean = source.mean(dim=dims, keepdim=True)
    donor_mean = donor.mean(dim=dims, keepdim=True)
    source_std = source.std(dim=dims, keepdim=True, unbiased=False).clamp_min(1e-6)
    donor_std = donor.std(dim=dims, keepdim=True, unbiased=False).clamp_min(1e-6)
    mixed_mean = alpha * source_mean + (1.0 - alpha) * donor_mean
    ratio = (donor_std / source_std).clamp(min_ratio, max_ratio)
    mixed_std = source_std * (alpha + (1.0 - alpha) * ratio)
    return (source - source_mean) / source_std * mixed_std + mixed_mean


@DATASET_REGISTRY.register()
class FrequencyPairedImageDataset(PairedImageDataset):
    """Apply conservative Haar high-band style mixing to an HR/LR pair.

    The low-frequency band is untouched.  LR is regenerated from the augmented
    HR using BasicSR's MATLAB-compatible bicubic downsampler, avoiding label
    mismatch.  Validation/test samples always follow ``PairedImageDataset``.
    """

    def __init__(self, opt):
        super().__init__(opt)
        aug = opt.get('frequency_style_aug', {})
        self.frequency_probability = float(aug.get('probability', 0.0))
        self.frequency_beta = float(aug.get('beta', 0.5))
        self.frequency_std_ratio = (
            float(aug.get('std_ratio_min', 0.67)),
            float(aug.get('std_ratio_max', 1.5)))
        if (self.mean is not None or self.std is not None) and self.frequency_probability > 0:
            raise ValueError('Frequency style augmentation must run before normalization.')

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        if (self.opt['phase'] != 'train' or self.frequency_probability <= 0 or
                random.random() >= self.frequency_probability):
            return sample

        donor_index = random.randrange(len(self.paths) - 1)
        if donor_index >= index:
            donor_index += 1
        donor = PairedImageDataset.__getitem__(self, donor_index)['gt']
        target = sample['gt']
        if target.shape[-2] % 2 or target.shape[-1] % 2:
            raise ValueError('Frequency style augmentation requires an even GT crop size.')

        ll, *target_high = _haar_dwt(target)
        _, *donor_high = _haar_dwt(donor)
        alpha = float(np.random.beta(self.frequency_beta, self.frequency_beta))
        min_ratio, max_ratio = self.frequency_std_ratio
        mixed_high = [_mix_band(source, style, alpha, min_ratio, max_ratio)
                      for source, style in zip(target_high, donor_high)]
        mixed_gt = _haar_iwt(ll, *mixed_high).clamp_(0.0, 1.0)
        mixed_lq = imresize(mixed_gt, 1.0 / float(self.opt['scale']),
                            antialiasing=True).clamp_(0.0, 1.0)
        sample['gt'] = mixed_gt
        sample['lq'] = mixed_lq
        return sample

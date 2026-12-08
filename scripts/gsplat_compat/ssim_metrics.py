"""Small dependency-free PSNR and SSIM metrics for the baseline runner."""

import torch
from torch import nn
import torch.nn.functional as F


def _ssim(prediction, target, data_range=1.0):
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("Expected matching NCHW image batches")
    channels = prediction.shape[1]
    coord = torch.arange(11, device=prediction.device, dtype=prediction.dtype) - 5
    gaussian = torch.exp(-(coord * coord) / (2.0 * 1.5 * 1.5))
    gaussian = gaussian / gaussian.sum()
    window = torch.outer(gaussian, gaussian).expand(channels, 1, 11, 11).contiguous()

    mean_a = F.conv2d(prediction, window, groups=channels)
    mean_b = F.conv2d(target, window, groups=channels)
    mean_a_sq = mean_a.square()
    mean_b_sq = mean_b.square()
    mean_ab = mean_a * mean_b
    var_a = (F.conv2d(prediction.square(), window, groups=channels) - mean_a_sq).clamp_min(0)
    var_b = (F.conv2d(target.square(), window, groups=channels) - mean_b_sq).clamp_min(0)
    cov_ab = F.conv2d(prediction * target, window, groups=channels) - mean_ab
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    value = ((2 * mean_ab + c1) * (2 * cov_ab + c2)) / (
        (mean_a_sq + mean_b_sq + c1) * (var_a + var_b + c2)
    )
    return value.mean()


class PeakSignalNoiseRatio(nn.Module):
    def __init__(self, data_range=1.0):
        super().__init__()
        self.data_range = float(data_range)

    def forward(self, prediction, target):
        mse = torch.mean((prediction - target) ** 2)
        return 10.0 * torch.log10((self.data_range**2) / mse)


class StructuralSimilarityIndexMeasure(nn.Module):
    def __init__(self, data_range=1.0):
        super().__init__()
        self.data_range = float(data_range)

    def forward(self, prediction, target):
        return _ssim(prediction, target, self.data_range)

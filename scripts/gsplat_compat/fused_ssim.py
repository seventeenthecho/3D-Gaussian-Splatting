"""Pure PyTorch SSIM fallback for the gsplat v1.5.3 example trainer.

This keeps the example's differentiable SSIM loss without compiling the
optional CUDA fused-ssim extension against B2's unrelated CUDA Toolkit 11.1.
It uses an 11x11 Gaussian window (sigma 1.5), valid convolution, and the
standard SSIM constants for data range 1.0. Floating-point results may differ
slightly from the fused extension.
"""

import torch
import torch.nn.functional as F


def fused_ssim(image_a, image_b, padding="valid"):
    if padding != "valid":
        raise ValueError("The project fallback supports padding='valid' only")
    if image_a.shape != image_b.shape or image_a.ndim != 4:
        raise ValueError("Expected matching NCHW image batches")

    channels = image_a.shape[1]
    coord = torch.arange(11, device=image_a.device, dtype=image_a.dtype) - 5
    gaussian = torch.exp(-(coord * coord) / (2.0 * 1.5 * 1.5))
    gaussian = gaussian / gaussian.sum()
    kernel = torch.outer(gaussian, gaussian)
    window = kernel.expand(channels, 1, 11, 11).contiguous()

    mean_a = F.conv2d(image_a, window, groups=channels)
    mean_b = F.conv2d(image_b, window, groups=channels)
    mean_a_sq = mean_a.square()
    mean_b_sq = mean_b.square()
    mean_ab = mean_a * mean_b

    var_a = (F.conv2d(image_a.square(), window, groups=channels) - mean_a_sq).clamp_min(0)
    var_b = (F.conv2d(image_b.square(), window, groups=channels) - mean_b_sq).clamp_min(0)
    cov_ab = F.conv2d(image_a * image_b, window, groups=channels) - mean_ab

    c1 = 0.01**2
    c2 = 0.03**2
    score = ((2 * mean_ab + c1) * (2 * cov_ab + c2)) / (
        (mean_a_sq + mean_b_sq + c1) * (var_a + var_b + c2)
    )
    return score.mean()

# Copyright 2026 the course project authors.
#
# Licensed under the Apache License, Version 2.0. You may obtain a copy of the License in the LICENSE file at the
# root of this repository or at http://www.apache.org/licenses/LICENSE-2.0
"""The blur image perturbation, on the same tensors and under the same rules as `perturbation_visual`.

The image is a float tensor on the [0, 1] scale, channel first, one image (C, H, W) or a batch (N, C, H, W).
The result is a new tensor of the same shape and dtype, clamped to [0, 1]; the input is never written into, and a
sigma of zero is the identity. `perturbation_visual.apply_params` calls this for a `blur` draw.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def gaussian_blur(image: torch.Tensor, sigma: float) -> torch.Tensor:
    """Blur with a Gaussian of standard deviation `sigma` pixels, separably, with reflected borders.

    The kernel reaches three standard deviations on each side and sums to 1, so a flat image stays flat. Each
    channel is blurred on its own. Computed in float32 and cast back to the image dtype.
    """
    if sigma <= 0.0:
        return image.clone()
    radius = max(1, math.ceil(3.0 * sigma))
    offsets = torch.arange(-radius, radius + 1, dtype=torch.float32, device=image.device)
    kernel = torch.exp(-0.5 * (offsets / sigma) ** 2)
    kernel = kernel / kernel.sum()
    height, width = int(image.shape[-2]), int(image.shape[-1])
    flat = image.reshape(-1, 1, height, width).to(torch.float32)
    flat = F.conv2d(F.pad(flat, (radius, radius, 0, 0), mode="reflect"), kernel.reshape(1, 1, 1, -1))
    flat = F.conv2d(F.pad(flat, (0, 0, radius, radius), mode="reflect"), kernel.reshape(1, 1, -1, 1))
    return flat.reshape(image.shape).to(image.dtype).clamp(0.0, 1.0)

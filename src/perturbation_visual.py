# Copyright 2026 the course project authors.
#
# Licensed under the Apache License, Version 2.0. You may obtain a copy of the License in the LICENSE file at the
# root of this repository or at http://www.apache.org/licenses/LICENSE-2.0
"""Image perturbations for the policy's camera inputs.

Every function takes a float image tensor on the [0, 1] scale, in channel first layout, either one image with
shape (C, H, W) or a batch with shape (N, C, H, W). That is the layout of the camera tensors after the LIBERO
processor and before the policy preprocessor resizes them. Each function returns a new tensor with the same
shape and dtype, clamped back to [0, 1], and never writes into its input. A parameter of zero is the identity.

This module does not read a spec and does not draw random numbers for the episode. The values come from
`perturbation_sample`, and the functions here only apply them.
"""

from __future__ import annotations

import torch


def adjust_brightness(image: torch.Tensor, delta: float) -> torch.Tensor:
    """Add `delta` to every value. A positive delta brightens and a negative delta darkens."""
    return (image + delta).clamp(0.0, 1.0)


def adjust_contrast(image: torch.Tensor, delta: float) -> torch.Tensor:
    """Scale the distance of every value from the image mean by the factor 1 + delta.

    The mean is taken over the whole image, per image in a batch, so a contrast change moves values toward or
    away from the image's own average brightness and does not change that average before clamping.
    """
    factor = 1.0 + delta
    mean = image.mean(dim=(-3, -2, -1), keepdim=True)
    return ((image - mean) * factor + mean).clamp(0.0, 1.0)


def shift_color(image: torch.Tensor, gains) -> torch.Tensor:
    """Multiply the red, green, and blue channels by one gain each.

    A gain of 1 leaves a channel alone. The sampler draws gains that average 1, so the shift changes the hue of
    the scene more than its overall brightness.
    """
    gains = torch.as_tensor(gains, dtype=image.dtype, device=image.device).reshape(3, 1, 1)
    return (image * gains).clamp(0.0, 1.0)


def camera_seed(pixel_seed: int, camera_index: int) -> int:
    """Seed for one camera on one decision. The two cameras must not receive the same noise pattern."""
    return (int(pixel_seed) * 2 + int(camera_index)) % (2 ** 63)


def add_gaussian_noise(image: torch.Tensor, sigma: float, seed: int) -> torch.Tensor:
    """Add zero-mean Gaussian noise with standard deviation `sigma` on the [0, 1] scale, then clamp.

    The noise comes from a private CPU generator seeded with `seed`, so the same seed gives bitwise identical
    noise, and the global PyTorch generator, which the policy's sampling may depend on, is never used. The
    noise is drawn in float32 and cast to the image dtype.
    """
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    noise = torch.randn(image.shape, generator=generator, dtype=torch.float32) * sigma
    return (image + noise.to(device=image.device, dtype=image.dtype)).clamp(0.0, 1.0)

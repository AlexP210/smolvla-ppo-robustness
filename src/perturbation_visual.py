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

try:
    from .perturbation_blur import gaussian_blur
    from . import perturbation_sample as sample
    from . import perturbation_spec as spec_module
except ImportError:
    from perturbation_blur import gaussian_blur
    import perturbation_sample as sample
    import perturbation_spec as spec_module

# The camera tensors in the dictionary that `adapt_observation` returns. Nothing else is ever changed.
IMAGE_KEYS = ("main_images", "wrist_images")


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


def burst_is_on(params: dict, decision: int) -> bool:
    """True while the burst covers this decision. It lasts `burst_length` consecutive decisions from the start."""
    start = int(params["start_decision"])
    return start <= int(decision) < start + int(params["burst_length"])


def add_distractor_burst(image: torch.Tensor, params: dict, decision: int) -> torch.Tensor:
    """Paint one solid square patch over the image while the burst is on, and return the image unchanged otherwise.

    The patch side is chosen so its area is the sampled fraction of the image, rounded to whole pixels. The
    patch is moved inward when needed so it always lies fully inside the image. The position and color are
    constant for the whole burst, so the patch stays in place across the decisions it covers.
    """
    out = image.clone()
    if not burst_is_on(params, decision):
        return out
    height, width = int(image.shape[-2]), int(image.shape[-1])
    side = max(1, min(height, width, round((float(params["area_fraction"]) * height * width) ** 0.5)))
    center_x, center_y = params["center"]
    left = min(max(round(center_x * width - side / 2), 0), width - side)
    top = min(max(round(center_y * height - side / 2), 0), height - side)
    color = torch.as_tensor(params["color"], dtype=image.dtype, device=image.device).reshape(3, 1, 1)
    out[..., top:top + side, left:left + side] = color
    return out


def apply_params(image: torch.Tensor, params: dict, camera_index: int = 0) -> torch.Tensor:
    """Apply the drawn parameters of one perturbation to one image, or a combined set in order.

    Parameters that describe the scene and not the image, such as an object shift or a camera move at reset, do
    nothing here. They are applied inside the simulator worker instead.
    """
    if not params.get("active"):
        return image
    name = params["name"]
    if name == spec_module.COMBINED:
        for part in params["components"]:
            image = apply_params(image, part, camera_index)
        return image
    if name == "brightness":
        return adjust_brightness(image, params["delta"])
    if name == "contrast":
        return adjust_contrast(image, params["delta"])
    if name == "color_shift":
        return shift_color(image, params["gains"])
    if name == "gaussian_noise":
        return add_gaussian_noise(image, params["sigma"], camera_seed(params["pixel_seed"], camera_index))
    if name == "distractor_burst":
        return add_distractor_burst(image, params, params["decision"])
    if name == "blur":
        return gaussian_blur(image, params["sigma_px"])
    return image


def perturb_images(env_obs: dict, spec: dict, episode_ids, decision: int, base_seed: int = 0) -> dict:
    """Return a copy of an observation dictionary whose camera images carry the perturbation.

    `episode_ids` has one id per row of the batch, in row order. Each row is perturbed from its own episode id,
    so a row gets the same result whatever the other rows are, and the same episode gets the same perturbation
    in every batch it appears in. Only the keys in `IMAGE_KEYS` are replaced, with new tensors. The states, the
    task text, and the input dictionary itself are not changed. The two cameras share the spec but get
    different noise patterns.

    An identity spec returns a copy that holds the original tensors.
    """
    spec = spec_module.validate_spec(spec)
    result = dict(env_obs)
    if spec_module.is_identity(spec):
        return result
    ids = [int(episode_id) for episode_id in episode_ids]
    for camera_index, key in enumerate(IMAGE_KEYS):
        images = env_obs.get(key)
        if images is None:
            continue
        if images.shape[0] != len(ids):
            raise ValueError("%s has %d rows and %d episode ids were given" % (key, images.shape[0], len(ids)))
        out = images.clone()
        for row, episode_id in enumerate(ids):
            params = sample.observation_params(spec, episode_id, decision, base_seed)
            out[row] = apply_params(images[row], params, camera_index)
        result[key] = out
    return result

#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for the blur image perturbation.

These do not import PPO, evaluation, the simulator, or LeRobot. Images are small tensors built in the test.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import perturbation_sample as sample  # noqa: E402
import perturbation_spec as ps  # noqa: E402
import perturbation_visual as pv  # noqa: E402
from perturbation_blur import gaussian_blur  # noqa: E402


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def _image() -> torch.Tensor:
    """A 2 by 2 image with three channels, values spread over the range."""
    return torch.tensor([[[0.1, 0.3], [0.5, 0.7]],
                         [[0.2, 0.4], [0.6, 0.8]],
                         [[0.0, 0.5], [0.5, 1.0]]], dtype=torch.float32)


def _reference_blur(image: torch.Tensor, sigma: float) -> torch.Tensor:
    """The blur written out directly: one weighted sum per pixel over reflected neighbors, rows then columns."""
    import math
    radius = max(1, math.ceil(3.0 * sigma))
    weights = [math.exp(-0.5 * (offset / sigma) ** 2) for offset in range(-radius, radius + 1)]
    total = sum(weights)
    weights = [w / total for w in weights]

    def reflect(index, size):
        while index < 0 or index >= size:
            index = -index if index < 0 else 2 * (size - 1) - index
        return index

    out = image.clone().to(torch.float64)
    for axis in (-1, -2):
        size = out.shape[axis]
        src = out.clone()
        for position in range(size):
            acc = torch.zeros_like(src.select(axis, 0))
            for k, w in enumerate(weights):
                acc += w * src.select(axis, reflect(position + k - radius, size))
            out.select(axis, position).copy_(acc)
    return out.to(image.dtype).clamp(0.0, 1.0)


def test_blur_matches_a_direct_weighted_sum() -> None:
    generator = torch.Generator().manual_seed(0)
    image = torch.rand(3, 9, 11, generator=generator)
    for sigma in (0.3, 1.0, 2.0):
        got = gaussian_blur(image, sigma)
        want = _reference_blur(image, sigma)
        _check(torch.allclose(got, want, atol=1e-6), "blur at sigma %s differs from the direct sum" % sigma)


def test_blur_keeps_a_flat_image_flat_and_zero_is_a_copy() -> None:
    flat = torch.full((3, 8, 8), 0.4)
    _check(torch.allclose(gaussian_blur(flat, 1.5), flat, atol=1e-6), "blur changed a flat image")
    image = _image()
    same = gaussian_blur(image, 0.0)
    _check(torch.equal(same, image) and same is not image, "sigma 0 must return an equal new tensor")


def test_blur_smooths_and_works_per_image_in_a_batch() -> None:
    step = torch.zeros(3, 8, 8)
    step[..., 4:] = 1.0
    blurred = gaussian_blur(step, 1.0)
    _check(0.0 < float(blurred[0, 0, 3]) < 0.5 < float(blurred[0, 0, 4]) < 1.0, "blur did not soften an edge")
    batch = torch.stack([step, torch.full((3, 8, 8), 0.2)])
    out = gaussian_blur(batch, 1.0)
    _check(torch.allclose(out[0], blurred) and torch.allclose(out[1], batch[1], atol=1e-6),
           "a batch row was blurred with another row's values")
    _check(out.dtype == batch.dtype and out.shape == batch.shape, "blur changed the shape or dtype")


def test_a_blur_spec_blurs_both_cameras_by_its_drawn_sigma() -> None:
    spec = {"schema": ps.SCHEMA, "name": "blur", "family": "visual", "split": "unseen", "severity": 3}
    generator = torch.Generator().manual_seed(1)
    obs = {"main_images": torch.rand(2, 3, 12, 12, generator=generator),
           "wrist_images": torch.rand(2, 3, 12, 12, generator=generator)}
    out = pv.perturb_images(obs, spec, [4, 9], decision=0)
    for row, episode_id in enumerate((4, 9)):
        sigma = sample.episode_params(spec, episode_id)["sigma_px"]
        _check(1.5 <= sigma <= 2.0, "unseen severity 3 drew sigma %s outside its band" % sigma)
        for key in ("main_images", "wrist_images"):
            _check(torch.allclose(out[key][row], gaussian_blur(obs[key][row], sigma)),
                   "%s row %d was not blurred by its own draw" % (key, row))


def main() -> None:
    test_blur_matches_a_direct_weighted_sum()
    test_blur_keeps_a_flat_image_flat_and_zero_is_a_copy()
    test_blur_smooths_and_works_per_image_in_a_batch()
    test_a_blur_spec_blurs_both_cameras_by_its_drawn_sigma()
    print("PERTURBATION_BLUR_PASS")


if __name__ == "__main__":
    main()

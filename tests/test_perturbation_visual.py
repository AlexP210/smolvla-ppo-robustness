#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for the image perturbations.

These do not import PPO, evaluation, the simulator, or LeRobot. Images are small tensors built in the test.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import perturbation_visual as pv  # noqa: E402


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def _image() -> torch.Tensor:
    """A 2 by 2 image with three channels, values spread over the range."""
    return torch.tensor([[[0.1, 0.3], [0.5, 0.7]],
                         [[0.2, 0.4], [0.6, 0.8]],
                         [[0.0, 0.5], [0.5, 1.0]]], dtype=torch.float32)


def test_brightness_adds_the_delta_and_clamps() -> None:
    image = _image()
    out = pv.adjust_brightness(image, 0.1)
    expected = (image + 0.1).clamp(0.0, 1.0)
    _check(torch.allclose(out, expected), "brightness must add the delta")
    _check(out[2, 1, 1].item() == 1.0, "a value pushed past 1 must clamp to 1")
    dark = pv.adjust_brightness(image, -0.25)
    _check(dark[2, 0, 0].item() == 0.0, "a value pushed below 0 must clamp to 0")
    _check(torch.allclose(dark[0, 1, 1], torch.tensor(0.45)), "a darkened value must drop by the delta")


def test_contrast_matches_the_closed_form_on_a_2x2_image() -> None:
    image = torch.tensor([[[0.2, 0.4], [0.6, 0.8]]], dtype=torch.float32)
    # The mean is 0.5. A delta of 0.5 gives factor 1.5, so each value moves 1.5 times as far from 0.5.
    out = pv.adjust_contrast(image, 0.5)
    expected = torch.tensor([[[0.05, 0.35], [0.65, 0.95]]])
    _check(torch.allclose(out, expected, atol=1e-6), "contrast must scale the distance from the mean")
    flat = pv.adjust_contrast(image, -1.0)
    _check(torch.allclose(flat, torch.full_like(image, 0.5)), "factor 0 must collapse the image to its mean")
    _check(torch.allclose(pv.adjust_contrast(image, 0.5).mean(), image.mean(), atol=1e-6),
           "contrast must keep the image mean when nothing clamps")


def test_zero_is_the_identity() -> None:
    image = _image()
    _check(torch.equal(pv.adjust_brightness(image, 0.0), image), "brightness 0 must be the identity")
    _check(torch.allclose(pv.adjust_contrast(image, 0.0), image, atol=1e-7), "contrast 0 must be the identity")


def test_values_stay_in_range_and_shape_and_dtype_are_kept() -> None:
    generator = torch.Generator().manual_seed(0)
    batch = torch.rand(3, 3, 8, 8, generator=generator)
    for out in (pv.adjust_brightness(batch, 0.4), pv.adjust_brightness(batch, -0.4),
                pv.adjust_contrast(batch, 0.65), pv.adjust_contrast(batch, -0.65)):
        _check(float(out.min()) >= 0.0 and float(out.max()) <= 1.0, "values left [0, 1]")
        _check(out.shape == batch.shape and out.dtype == torch.float32, "shape and dtype must be kept")


def test_the_input_is_never_written_into() -> None:
    image = _image()
    snapshot = image.clone()
    pv.adjust_brightness(image, 0.3)
    pv.adjust_contrast(image, 0.3)
    _check(torch.equal(image, snapshot), "a perturbation wrote into its input")


def test_contrast_is_per_image_in_a_batch() -> None:
    bright = torch.full((1, 2, 2), 0.8)
    dark = torch.full((1, 2, 2), 0.2)
    bright[0, 0, 0] = 0.6
    dark[0, 0, 0] = 0.4
    batch = torch.stack([bright, dark])
    out = pv.adjust_contrast(batch, 0.5)
    _check(torch.allclose(out[0], pv.adjust_contrast(bright, 0.5)), "batch row 0 must match the single image")
    _check(torch.allclose(out[1], pv.adjust_contrast(dark, 0.5)), "batch row 1 must match the single image")


def test_color_shift_scales_each_channel() -> None:
    image = _image()
    out = pv.shift_color(image, [1.1, 1.0, 0.9])
    _check(torch.allclose(out[0], (image[0] * 1.1).clamp(0, 1)), "the red channel must scale by its gain")
    _check(torch.equal(out[1], image[1]), "a gain of 1 must leave the green channel alone")
    _check(torch.allclose(out[2], image[2] * 0.9), "the blue channel must scale by its gain")
    _check(pv.shift_color(image, [2.0, 2.0, 2.0]).max().item() == 1.0, "a large gain must clamp to 1")


def test_color_shift_identity_and_batches() -> None:
    image = _image()
    _check(torch.equal(pv.shift_color(image, [1.0, 1.0, 1.0]), image), "gains of 1 must be the identity")
    batch = torch.stack([image, image * 0.5])
    out = pv.shift_color(batch, [1.2, 1.0, 0.8])
    _check(out.shape == batch.shape and out.dtype == torch.float32, "shape and dtype must be kept")
    _check(torch.allclose(out[1], pv.shift_color(batch[1], [1.2, 1.0, 0.8])), "batch rows must match singles")
    snapshot = batch.clone()
    pv.shift_color(batch, [0.9, 1.1, 1.0])
    _check(torch.equal(batch, snapshot), "color shift wrote into its input")


def main() -> None:
    test_brightness_adds_the_delta_and_clamps()
    test_contrast_matches_the_closed_form_on_a_2x2_image()
    test_zero_is_the_identity()
    test_values_stay_in_range_and_shape_and_dtype_are_kept()
    test_the_input_is_never_written_into()
    test_contrast_is_per_image_in_a_batch()
    test_color_shift_scales_each_channel()
    test_color_shift_identity_and_batches()
    print("PERTURBATION_VISUAL_PASS")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for the perturbation specification.

These do not import PPO, evaluation, the simulator, or PyTorch. They check the registry of ranges, the
validation of documents, and the identity rules.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import perturbation_spec as ps  # noqa: E402


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def test_every_name_has_three_bands_in_both_splits() -> None:
    for name, entry in ps.REGISTRY.items():
        _check(entry["family"] in ps.FAMILIES, "%s has an unknown family" % name)
        _check(entry["stage"] in ps.STAGES, "%s has an unknown stage" % name)
        _check(entry["randomness"] in ps.RANDOMNESS, "%s has an unknown default randomness" % name)
        for param, spec in entry["params"].items():
            for split in ("seen", "unseen"):
                _check(len(spec[split]) == 3, "%s.%s needs three %s bands" % (name, param, split))
                for low, high in spec[split]:
                    _check(0.0 <= low <= high, "%s.%s has a malformed band %r" % (name, param, (low, high)))


def test_seen_and_unseen_never_overlap() -> None:
    for name, entry in ps.REGISTRY.items():
        for param, spec in entry["params"].items():
            seen_lows = [low for low, _ in spec["seen"]]
            seen_highs = [high for _, high in spec["seen"]]
            unseen_lows = [low for low, _ in spec["unseen"]]
            unseen_highs = [high for _, high in spec["unseen"]]
            if entry["descending"] and param == ps.main_param(name):
                # Smaller is stronger, so unseen must sit entirely below seen.
                _check(max(unseen_highs) <= min(seen_lows),
                       "%s.%s unseen range overlaps the seen range" % (name, param))
            else:
                _check(max(seen_highs) <= min(unseen_lows),
                       "%s.%s seen range overlaps the unseen range" % (name, param))


def test_bands_grow_with_severity_and_form_one_ladder() -> None:
    for name, entry in ps.REGISTRY.items():
        for param, spec in entry["params"].items():
            ladder = list(spec["seen"]) + list(spec["unseen"])
            for before, after in zip(ladder, ladder[1:]):
                if entry["descending"] and param == ps.main_param(name):
                    _check(after[1] <= before[0], "%s.%s ladder is not decreasing" % (name, param))
                else:
                    _check(before[1] <= after[0], "%s.%s ladder is not increasing" % (name, param))


def test_spatial_shifts_stay_inside_the_declared_bound() -> None:
    for name in ("target_shift", "receptacle_shift"):
        high = ps.band(name, "distance_m", "unseen", 3)[1]
        _check(high <= ps.MAX_SHIFT_M + 1e-12, "%s can move an object past the bound" % name)


def test_band_lookup_rejects_bad_requests() -> None:
    _check(ps.band("brightness", "delta", "seen", 1) == (0.02, 0.05), "band lookup returned the wrong range")
    for args in (("nope", "delta", "seen", 1), ("brightness", "nope", "seen", 1),
                 ("brightness", "delta", "nominal", 1), ("brightness", "delta", "seen", 0),
                 ("brightness", "delta", "seen", 4)):
        try:
            ps.band(*args)
        except ValueError:
            continue
        raise SystemExit("band accepted %r" % (args,))


def main() -> None:
    test_every_name_has_three_bands_in_both_splits()
    test_seen_and_unseen_never_overlap()
    test_bands_grow_with_severity_and_form_one_ladder()
    test_spatial_shifts_stay_inside_the_declared_bound()
    test_band_lookup_rejects_bad_requests()
    print("PERTURBATION_SPEC_PASS")


if __name__ == "__main__":
    main()

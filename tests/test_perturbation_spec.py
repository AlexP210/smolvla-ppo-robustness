#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for the perturbation specification.

These do not import PPO, evaluation, the simulator, or PyTorch. They check the registry of ranges, the
validation of documents, and the identity rules.
"""

import copy
import os
import sys
import tempfile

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
    _check(ps.band("brightness", "delta", "seen", 1) == (0.02, 0.10), "band lookup returned the wrong range")
    for args in (("nope", "delta", "seen", 1), ("brightness", "nope", "seen", 1),
                 ("brightness", "delta", "nominal", 1), ("brightness", "delta", "seen", 0),
                 ("brightness", "delta", "seen", 4)):
        try:
            ps.band(*args)
        except ValueError:
            continue
        raise SystemExit("band accepted %r" % (args,))


CONTRACT_EXAMPLE = {
    "schema": "perturbation_v1", "name": "brightness", "family": "visual", "split": "seen",
    "severity": 2, "params": {"delta": 0.11},
}


def _rejects(document, fragment: str, message: str) -> None:
    try:
        ps.validate_spec(document)
    except ValueError as error:
        _check(fragment in str(error), "%s, but the error said %r" % (message, str(error)))
        return
    raise SystemExit(message)


def test_the_contract_example_loads_with_defaults_filled_in() -> None:
    spec = ps.validate_spec(CONTRACT_EXAMPLE)
    _check(spec["probability"] == 1.0, "probability must default to 1")
    _check(spec["randomness"] == "episode", "brightness must default to episode level randomness")
    _check(spec["params"] == {"delta": 0.11}, "params must survive validation")
    extra = dict(CONTRACT_EXAMPLE, unknown_key="ignored")
    _check("unknown_key" not in ps.validate_spec(extra), "a reader must ignore keys it does not know")


def test_bad_documents_are_rejected() -> None:
    cases = [
        (dict(CONTRACT_EXAMPLE, schema="perturbation_v2"), "schema", "wrong schema"),
        (dict(CONTRACT_EXAMPLE, name="sepia"), "unknown perturbation name", "unknown name"),
        (dict(CONTRACT_EXAMPLE, family="spatial"), "family", "family that does not match the name"),
        (dict(CONTRACT_EXAMPLE, severity=4), "severity", "severity above 3"),
        (dict(CONTRACT_EXAMPLE, severity=-1), "severity", "negative severity"),
        (dict(CONTRACT_EXAMPLE, severity=True), "severity", "a boolean severity"),
        (dict(CONTRACT_EXAMPLE, probability=1.5), "probability", "probability above 1"),
        (dict(CONTRACT_EXAMPLE, probability=-0.1), "probability", "negative probability"),
        (dict(CONTRACT_EXAMPLE, randomness="sometimes"), "randomness", "unknown randomness level"),
        (dict(CONTRACT_EXAMPLE, name="target_shift", family="spatial", params={}, randomness="observation"),
         "randomness", "observation randomness on a reset perturbation"),
        (dict(CONTRACT_EXAMPLE, params={"gain": 0.06}), "no parameter", "unknown parameter"),
        (dict(CONTRACT_EXAMPLE, params={"delta": "0.06"}), "must be a number", "string parameter"),
    ]
    for document, fragment, message in cases:
        _rejects(document, fragment, "validation accepted a " + message)


def test_a_document_cannot_be_both_seen_and_unseen() -> None:
    for split in (["seen", "unseen"], "seen,unseen", "seen+unseen", ("seen", "unseen"), None, "train"):
        _rejects(dict(CONTRACT_EXAMPLE, split=split), "split", "validation accepted split %r" % (split,))


def test_fixed_params_must_sit_in_their_own_band() -> None:
    # The original contract example, delta 0.2 under seen, lies in the unseen range here and must not load.
    _rejects(dict(CONTRACT_EXAMPLE, params={"delta": 0.2}), "outside", "a seen spec with an unseen magnitude")
    for delta in (-0.11, 0.10, 0.125):
        ps.validate_spec(dict(CONTRACT_EXAMPLE, params={"delta": delta}))
    unseen = dict(CONTRACT_EXAMPLE, split="unseen", severity=1)
    _rejects(dict(unseen, params={"delta": 0.06}), "outside", "an unseen spec with a seen magnitude")
    ps.validate_spec(dict(unseen, params={"delta": -0.15}))
    noise = {"schema": "perturbation_v1", "name": "gaussian_noise", "family": "visual", "split": "seen",
             "severity": 1, "params": {"sigma": -0.007}}
    _rejects(noise, "negative", "a negative noise sigma")


def test_save_and_load_round_trip_keeps_params() -> None:
    original = ps.validate_spec(dict(CONTRACT_EXAMPLE, probability=0.5, randomness="observation"))
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "spec.json")
        ps.save_spec(original, path)
        loaded = ps.load_spec(path)
        _check(loaded == original, "a saved spec must load back equal")
        _check(loaded["params"] == {"delta": 0.11}, "params must survive the round trip")
        bad = copy.deepcopy(original)
        bad["severity"] = 9
        bad_path = os.path.join(folder, "bad.json")
        try:
            ps.save_spec(bad, bad_path)
        except ValueError:
            _check(not os.path.exists(bad_path), "an invalid spec must not leave a file behind")
        else:
            raise SystemExit("save_spec wrote an invalid spec")


def _every_name_spec(split: str, severity: int, **extra) -> list:
    return [dict({"schema": "perturbation_v1", "name": name, "family": entry["family"], "split": split,
                  "severity": severity, "params": {}}, **extra) for name, entry in ps.REGISTRY.items()]


def test_severity_zero_is_the_identity_for_every_name() -> None:
    for split in ("seen", "unseen"):
        for spec in _every_name_spec(split, 0):
            _check(ps.is_identity(spec), "%s severity 0 under %s must be the identity" % (spec["name"], split))
            _check(ps.normalized(spec) == ps.identity_spec(),
                   "%s severity 0 must compare equal to the identity" % spec["name"])


def test_the_nominal_split_is_the_identity_at_any_severity_and_probability() -> None:
    for severity in ps.SEVERITIES:
        for probability in (0.0, 0.5, 1.0):
            for spec in _every_name_spec("nominal", severity, probability=probability):
                _check(ps.is_identity(spec), "%s nominal must be the identity" % spec["name"])
                _check(ps.normalized(spec) == ps.identity_spec(), "nominal must normalize to the identity")


def test_a_real_perturbation_is_not_the_identity() -> None:
    for split in ("seen", "unseen"):
        for spec in _every_name_spec(split, 1):
            _check(not ps.is_identity(spec), "%s severity 1 under %s must change something" % (spec["name"], split))
            _check(ps.normalized(spec) != ps.identity_spec(), "a real perturbation equals the identity")


def test_an_identity_spec_cannot_carry_params() -> None:
    _rejects(dict(CONTRACT_EXAMPLE, severity=0), "empty params", "severity 0 with a fixed parameter")
    _rejects(dict(CONTRACT_EXAMPLE, split="nominal"), "empty params", "nominal with a fixed parameter")


def _combined(split: str, *components, severity: int = 2) -> dict:
    return {"schema": "perturbation_v1", "name": "combined", "family": "combined", "split": split,
            "severity": severity, "components": list(components)}


def _component(name: str, split: str, severity: int) -> dict:
    return {"schema": "perturbation_v1", "name": name, "family": ps.REGISTRY[name]["family"], "split": split,
            "severity": severity, "params": {}}


def test_a_combined_spec_round_trips_and_keeps_its_components() -> None:
    spec = ps.validate_spec(_combined("seen", _component("brightness", "seen", 2),
                                      _component("target_shift", "seen", 1)))
    _check([c["name"] for c in spec["components"]] == ["brightness", "target_shift"],
           "components must keep their order")
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "combined.json")
        ps.save_spec(spec, path)
        _check(ps.load_spec(path) == spec, "a combined spec must load back equal")


def test_a_combined_spec_cannot_mix_splits() -> None:
    mixed = _combined("seen", _component("brightness", "seen", 2), _component("contrast", "unseen", 1))
    _rejects(mixed, "split of the combined spec", "a combined spec that mixes seen and unseen components")
    _rejects(_combined("unseen", _component("brightness", "seen", 2)), "split of the combined spec",
             "components whose split differs from the combined spec")


def test_a_combined_spec_rejects_bad_shapes() -> None:
    _rejects(_combined("seen"), "non-empty list", "a combined spec with no components")
    nested = _combined("seen", _combined("seen", _component("brightness", "seen", 1)))
    _rejects(nested, "another combined", "a nested combined spec")
    _rejects(dict(_combined("seen", _component("brightness", "seen", 1)), family="visual"), "family",
             "a combined spec with the wrong family")
    _rejects(dict(_combined("seen", _component("brightness", "seen", 1)), params={"delta": 0.1}), "no params",
             "a combined spec with params of its own")


def test_a_combined_spec_of_identity_components_is_the_identity() -> None:
    zero = _combined("seen", _component("brightness", "seen", 0), _component("contrast", "seen", 0))
    _check(ps.is_identity(zero), "combined components at severity 0 must be the identity")
    _check(ps.normalized(zero) == ps.identity_spec(), "that combined spec must normalize to the identity")
    _check(ps.is_identity(_combined("nominal", _component("brightness", "nominal", 3))),
           "a nominal combined spec must be the identity")
    _check(ps.is_identity(_combined("seen", _component("brightness", "seen", 2), severity=0)),
           "a combined spec at severity 0 must be the identity")
    live = _combined("seen", _component("brightness", "seen", 0), _component("contrast", "seen", 1))
    _check(not ps.is_identity(live), "one live component keeps the combined spec from being the identity")


def main() -> None:
    test_every_name_has_three_bands_in_both_splits()
    test_seen_and_unseen_never_overlap()
    test_bands_grow_with_severity_and_form_one_ladder()
    test_spatial_shifts_stay_inside_the_declared_bound()
    test_band_lookup_rejects_bad_requests()
    test_the_contract_example_loads_with_defaults_filled_in()
    test_bad_documents_are_rejected()
    test_a_document_cannot_be_both_seen_and_unseen()
    test_fixed_params_must_sit_in_their_own_band()
    test_save_and_load_round_trip_keeps_params()
    test_severity_zero_is_the_identity_for_every_name()
    test_the_nominal_split_is_the_identity_at_any_severity_and_probability()
    test_a_real_perturbation_is_not_the_identity()
    test_an_identity_spec_cannot_carry_params()
    test_a_combined_spec_round_trips_and_keeps_its_components()
    test_a_combined_spec_cannot_mix_splits()
    test_a_combined_spec_rejects_bad_shapes()
    test_a_combined_spec_of_identity_components_is_the_identity()
    print("PERTURBATION_SPEC_PASS")


if __name__ == "__main__":
    main()

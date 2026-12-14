#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for the language perturbation and its paraphrase table.

These do not import PPO, evaluation, the simulator, LeRobot, or PyTorch.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import paraphrases  # noqa: E402
import perturbation_language as pl  # noqa: E402
import perturbation_sample as sample  # noqa: E402
import perturbation_spec as ps  # noqa: E402

TASK_3 = paraphrases.ORIGINALS[("libero_10", 3)]
TASK_7 = paraphrases.ORIGINALS[("libero_10", 7)]


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def _spec(split="seen", severity=1, **extra):
    return dict({"schema": ps.SCHEMA, "name": "language", "family": "language", "split": split,
                 "severity": severity}, **extra)


def _obs(*texts):
    images = object()
    return {"main_images": images, "states": [0.0] * len(texts), "task_descriptions": list(texts)}


def test_every_task_has_an_original_and_two_variants_per_tier() -> None:
    _check(set(paraphrases.ORIGINALS) == set(paraphrases.PARAPHRASES), "originals and paraphrases cover other tasks")
    _check(len(set(paraphrases.ORIGINALS.values())) == len(paraphrases.ORIGINALS), "two tasks share an instruction")
    for key, tiers in paraphrases.PARAPHRASES.items():
        _check(paraphrases.task_of(paraphrases.ORIGINALS[key]) == key, "%s does not map back to itself" % (key,))
        for tier in paraphrases.TIERS:
            _check(len(tiers[tier]) >= 2, "%s tier %d needs two variants" % (key, tier))
            for text in tiers[tier]:
                _check(text != paraphrases.ORIGINALS[key], "%s tier %d repeats the original" % (key, tier))
        texts = [text for tier in paraphrases.TIERS for text in tiers[tier]]
        _check(len(texts) == len(set(texts)), "%s has a sentence in two tiers" % (key,))


def test_seen_draws_tiers_one_to_three_and_unseen_draws_four_to_six() -> None:
    for split, allowed in (("seen", {1, 2, 3}), ("unseen", {4, 5, 6})):
        tiers = set()
        for severity in (1, 2, 3):
            for episode_id in range(40):
                tier = sample.episode_params(_spec(split, severity), episode_id)["tier"]
                low, high = ps.band("language", "tier", split, severity)
                _check(low <= tier <= high, "%s %d drew tier %d" % (split, severity, tier))
                tiers.add(tier)
        _check(tiers == allowed, "%s drew tiers %s, expected %s" % (split, sorted(tiers), sorted(allowed)))


def test_each_row_reads_a_paraphrase_of_its_own_task_at_the_drawn_tier() -> None:
    spec = _spec("unseen", 2)
    out = pl.perturb_instructions(_obs(TASK_3, TASK_7), spec, [3, 8])
    for text, original, episode_id in zip(out["task_descriptions"], (TASK_3, TASK_7), (3, 8)):
        params = sample.episode_params(spec, episode_id)
        key = paraphrases.task_of(original)
        _check(text in paraphrases.PARAPHRASES[key][params["tier"]],
               "%r is not a tier %d paraphrase of %r" % (text, params["tier"], original))


def test_a_row_depends_on_its_episode_id_and_not_on_the_batch() -> None:
    spec = _spec("seen", 2)
    alone = pl.perturb_instructions(_obs(TASK_3), spec, [21])["task_descriptions"][0]
    batched = pl.perturb_instructions(_obs(TASK_7, TASK_3, TASK_3), spec, [4, 21, 22])["task_descriptions"]
    _check(batched[1] == alone, "the same episode read another paraphrase in another batch")
    # Seen severity 1 is tier 1 only, so any variety across episodes comes from the variant draw.
    texts = {pl.perturb_instructions(_obs(TASK_3), _spec("seen", 1), [e])["task_descriptions"][0] for e in range(30)}
    _check(texts == set(paraphrases.PARAPHRASES[("libero_10", 3)][1]),
           "episodes did not spread over the tier 1 variants: %r" % (texts,))


def test_only_the_instructions_change_and_the_input_is_not_written_into() -> None:
    obs = _obs(TASK_3, TASK_7)
    before = list(obs["task_descriptions"])
    out = pl.perturb_instructions(obs, _spec(), [0, 1])
    _check(obs["task_descriptions"] == before, "the input list was changed")
    _check(out["task_descriptions"] is not obs["task_descriptions"], "the result must hold a new list")
    _check(out["main_images"] is obs["main_images"] and out["states"] is obs["states"], "other keys changed")
    _check(all(a != b for a, b in zip(out["task_descriptions"], before)), "a row kept its original instruction")


def test_identity_other_perturbations_and_probability_zero_keep_the_original() -> None:
    texts = [TASK_3, TASK_7]
    for spec in (_spec("nominal", 0), _spec("seen", 0), _spec("seen", 3, probability=0.0),
                 {"schema": ps.SCHEMA, "name": "blur", "family": "visual", "split": "seen", "severity": 3}):
        out = pl.perturb_instructions(_obs(*texts), spec, [0, 1])
        _check(out["task_descriptions"] == texts, "%s changed the instruction" % spec["name"])


def test_a_combined_spec_applies_its_language_part() -> None:
    combined = {"schema": ps.SCHEMA, "name": "combined", "family": "combined", "split": "unseen", "severity": 3,
                "components": [{"schema": ps.SCHEMA, "name": "blur", "family": "visual", "split": "unseen",
                                "severity": 1}, _spec("unseen", 3)]}
    out = pl.perturb_instructions(_obs(TASK_3), combined, [6])["task_descriptions"][0]
    _check(out in paraphrases.PARAPHRASES[("libero_10", 3)][6], "the combined language part was not applied")


def test_an_unknown_instruction_and_a_wrong_row_count_are_errors() -> None:
    for obs, ids, fragment in ((_obs("open the top drawer"), [0], "no paraphrases"),
                               (_obs(TASK_3, TASK_7), [0], "episode ids")):
        try:
            pl.perturb_instructions(obs, _spec(), ids)
        except ValueError as error:
            _check(fragment in str(error), "wrong error: %s" % error)
        else:
            raise SystemExit("expected an error containing %r" % fragment)


def test_language_is_its_own_family_at_the_instruction_stage_and_only_episode_level() -> None:
    entry = ps.REGISTRY["language"]
    _check(entry["family"] == "language" and entry["stage"] == "instruction", "language is misfiled")
    try:
        ps.validate_spec(_spec(randomness="observation"))
    except ValueError:
        pass
    else:
        raise SystemExit("language must not be redrawn on every decision")


def main() -> None:
    test_every_task_has_an_original_and_two_variants_per_tier()
    test_seen_draws_tiers_one_to_three_and_unseen_draws_four_to_six()
    test_each_row_reads_a_paraphrase_of_its_own_task_at_the_drawn_tier()
    test_a_row_depends_on_its_episode_id_and_not_on_the_batch()
    test_only_the_instructions_change_and_the_input_is_not_written_into()
    test_identity_other_perturbations_and_probability_zero_keep_the_original()
    test_a_combined_spec_applies_its_language_part()
    test_an_unknown_instruction_and_a_wrong_row_count_are_errors()
    test_language_is_its_own_family_at_the_instruction_stage_and_only_episode_level()
    print("PERTURBATION_LANGUAGE_PASS")


if __name__ == "__main__":
    main()

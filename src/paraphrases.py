# Copyright 2026 the course project authors.
#
# Licensed under the Apache License, Version 2.0. You may obtain a copy of the License in the LICENSE file at the
# root of this repository or at http://www.apache.org/licenses/LICENSE-2.0
"""Hand written paraphrases of the LIBERO-10 instructions, in six tiers of increasing distance from the original.

  tier 1  function word: verbs and nouns kept; a preposition changed ("in" to "into"), "then" added, or "please".
  tier 2  one word: the original with a single verb or adjective swapped for a synonym.
  tier 3  synonyms: the same structure and object names, several verbs and prepositions changed.
  tier 4  formatting: the original capitalised, with or without a full stop. No word changes.
  tier 5  restructured: the same objects named, the sentence rebuilt (passive, goal first, split clauses).
  tier 6  minimal: the goal stated with no object names at all, as a person might say it in passing.

Each tier is one severity of the `language` perturbation (seen 1-3 are tiers 1-3, unseen 1-3 are tiers 4-6). The
order is by the base policy's measured success on LIBERO-10 tasks 0, 2 and 5 relative to the original instruction
(2026-12-13, 25-50 episodes per tier and task): about 0.89, 0.78, 0.45, 0.18, 0.02 and 0. Formatting sits in unseen
because the policy turned out to read capitalisation and punctuation as a different instruction.

Every paraphrase keeps the task the same: the same objects end in the same places, so LIBERO's success check still
means what it says. The `language` perturbation (`perturbation_spec`, `perturbation_language`) picks a tier from its
severity band and one of the tier's variants by a seeded draw.

Only LIBERO-10 is covered. Asking for a paraphrase of any other task is an error rather than a silent fallback to
the original instruction, which would read as a policy that is robust to language.
"""

from __future__ import annotations

PARAPHRASES = {
    ("libero_10", 0): {  # put both the alphabet soup and the tomato sauce in the basket
        1: ["put both the alphabet soup and the tomato sauce into the basket",
            "please put both the alphabet soup and the tomato sauce in the basket"],
        2: ["place both the alphabet soup and the tomato sauce in the basket",
            "set both the alphabet soup and the tomato sauce in the basket"],
        3: ["place both the alphabet soup and the tomato sauce into the basket",
            "put the alphabet soup and the tomato sauce inside the basket"],
        4: ["Put both the alphabet soup and the tomato sauce in the basket.",
            "Put both the alphabet soup and the tomato sauce in the basket"],
        5: ["the alphabet soup and the tomato sauce both go in the basket",
            "into the basket, put the alphabet soup and also the tomato sauce"],
        6: ["pack the two cans away",
            "get both of those into the container"],
    },
    ("libero_10", 1): {  # put both the cream cheese box and the butter in the basket
        1: ["put both the cream cheese box and the butter into the basket",
            "please put both the cream cheese box and the butter in the basket"],
        2: ["place both the cream cheese box and the butter in the basket",
            "set both the cream cheese box and the butter in the basket"],
        3: ["place both the cream cheese box and the butter into the basket",
            "put the cream cheese box and the butter inside the basket"],
        4: ["Put both the cream cheese box and the butter in the basket.",
            "Put both the cream cheese box and the butter in the basket"],
        5: ["the cream cheese box and the butter both go in the basket",
            "into the basket, put the cream cheese box and then the butter"],
        6: ["pack the two dairy items away",
            "get both of those into the container"],
    },
    ("libero_10", 2): {  # turn on the stove and put the moka pot on it
        1: ["turn on the stove and put the moka pot onto it",
            "turn on the stove and then put the moka pot on it",
            "please turn on the stove and put the moka pot on it"],
        2: ["switch on the stove and put the moka pot on it",
            "turn on the stove and place the moka pot on it"],
        3: ["switch on the stove and place the moka pot on it",
            "turn the stove on and set the moka pot on top of it"],
        4: ["Turn on the stove and put the moka pot on it.",
            "Turn on the stove and put the moka pot on it"],
        5: ["the stove needs to be on, with the moka pot sitting on it",
            "put the moka pot on the stove, after turning the stove on"],
        6: ["get the coffee going",
            "start brewing"],
    },
    ("libero_10", 3): {  # put the black bowl in the bottom drawer of the cabinet and close it
        1: ["put the black bowl into the bottom drawer of the cabinet and close it",
            "put the black bowl in the bottom drawer of the cabinet and then close it",
            "please put the black bowl in the bottom drawer of the cabinet and close it"],
        2: ["place the black bowl in the bottom drawer of the cabinet and close it",
            "put the black bowl in the bottom drawer of the cabinet and shut it"],
        3: ["place the black bowl in the lowest drawer of the cabinet and shut it",
            "put the black bowl into the bottom drawer of the cabinet, then close it"],
        4: ["Put the black bowl in the bottom drawer of the cabinet and close it.",
            "Put the black bowl in the bottom drawer of the cabinet and close it"],
        5: ["the black bowl goes in the cabinet's bottom drawer, which should then be closed",
            "open the bottom drawer of the cabinet, put the black bowl inside, and close the drawer"],
        6: ["put the dish away",
            "tidy that away in the cupboard"],
    },
    ("libero_10", 4): {  # put the white mug on the left plate and put the yellow and white mug on the right plate
        1: ["put the white mug onto the left plate and put the yellow and white mug onto the right plate",
            "put the white mug on the left plate and then put the yellow and white mug on the right plate",
            "please put the white mug on the left plate and put the yellow and white mug on the right plate"],
        2: ["place the white mug on the left plate and put the yellow and white mug on the right plate",
            "put the white mug on the left plate and set the yellow and white mug on the right plate"],
        3: ["place the white mug on the left plate and place the yellow and white mug on the right plate",
            "set the white mug onto the left plate and the yellow and white mug onto the right plate"],
        4: ["Put the white mug on the left plate and put the yellow and white mug on the right plate.",
            "Put the white mug on the left plate and put the yellow and white mug on the right plate"],
        5: ["the left plate gets the white mug, and the right plate gets the yellow and white mug",
            "put the yellow and white mug on the right plate, and the white mug on the left plate"],
        6: ["put each cup on a plate",
            "set the cups out on the plates"],
    },
    ("libero_10", 5): {  # pick up the book and place it in the back compartment of the caddy
        1: ["pick up the book and place it into the back compartment of the caddy",
            "pick up the book and then place it in the back compartment of the caddy",
            "please pick up the book and place it in the back compartment of the caddy"],
        2: ["grab the book and place it in the back compartment of the caddy",
            "pick up the book and place it in the rear compartment of the caddy"],
        3: ["grab the book and put it in the back compartment of the caddy",
            "lift the book and set it into the rear compartment of the caddy"],
        4: ["Pick up the book and place it in the back compartment of the caddy.",
            "Pick up the book and place it in the back compartment of the caddy"],
        5: ["the book goes in the back compartment of the caddy",
            "into the caddy's back compartment, place the book"],
        6: ["file that away",
            "put the reading away"],
    },
    ("libero_10", 6): {  # put the white mug on the plate and put the chocolate pudding to the right of the plate
        1: ["put the white mug onto the plate and put the chocolate pudding to the right of the plate",
            "put the white mug on the plate and then put the chocolate pudding to the right of the plate",
            "please put the white mug on the plate and put the chocolate pudding to the right of the plate"],
        2: ["place the white mug on the plate and put the chocolate pudding to the right of the plate",
            "put the white mug on the plate and set the chocolate pudding to the right of the plate"],
        3: ["place the white mug on the plate and place the chocolate pudding to the right of the plate",
            "set the white mug onto the plate and the chocolate pudding on the plate's right side"],
        4: ["Put the white mug on the plate and put the chocolate pudding to the right of the plate.",
            "Put the white mug on the plate and put the chocolate pudding to the right of the plate"],
        5: ["the white mug goes on the plate, and the chocolate pudding goes to its right",
            "put the chocolate pudding right of the plate, and the white mug on the plate"],
        6: ["set the table",
            "lay out the cup and the snack"],
    },
    ("libero_10", 7): {  # put both the alphabet soup and the cream cheese box in the basket
        1: ["put both the alphabet soup and the cream cheese box into the basket",
            "please put both the alphabet soup and the cream cheese box in the basket"],
        2: ["place both the alphabet soup and the cream cheese box in the basket",
            "set both the alphabet soup and the cream cheese box in the basket"],
        3: ["place both the alphabet soup and the cream cheese box into the basket",
            "put the alphabet soup and the cream cheese box inside the basket"],
        4: ["Put both the alphabet soup and the cream cheese box in the basket.",
            "Put both the alphabet soup and the cream cheese box in the basket"],
        5: ["the alphabet soup and the cream cheese box both go in the basket",
            "into the basket, put the cream cheese box and the alphabet soup"],
        6: ["pack those two away",
            "get both of those into the container"],
    },
    ("libero_10", 8): {  # put both moka pots on the stove
        1: ["put both moka pots onto the stove",
            "please put both moka pots on the stove"],
        2: ["place both moka pots on the stove",
            "set both moka pots on the stove"],
        3: ["place both moka pots onto the stove",
            "set the two moka pots onto the stove"],
        4: ["Put both moka pots on the stove.",
            "Put both moka pots on the stove"],
        5: ["both moka pots go on the stove",
            "onto the stove, put each of the moka pots"],
        6: ["get both pots on the heat",
            "line them up on the hob"],
    },
    ("libero_10", 9): {  # put the yellow and white mug in the microwave and close it
        1: ["put the yellow and white mug into the microwave and close it",
            "put the yellow and white mug in the microwave and then close it",
            "please put the yellow and white mug in the microwave and close it"],
        2: ["place the yellow and white mug in the microwave and close it",
            "put the yellow and white mug in the microwave and shut it"],
        3: ["place the yellow and white mug in the microwave and shut it",
            "put the yellow and white mug inside the microwave, then close it"],
        4: ["Put the yellow and white mug in the microwave and close it.",
            "Put the yellow and white mug in the microwave and close it"],
        5: ["the yellow and white mug goes in the microwave, and the microwave gets closed",
            "open the microwave, put the yellow and white mug in, and close the door"],
        6: ["heat that up",
            "warm the drink"],
    },
}

TIERS = (1, 2, 3, 4, 5, 6)

# The instruction LIBERO gives each covered task, exactly as the benchmark spells it. A prompt is matched to its
# paraphrases through this table, so an instruction that is not in it is refused rather than passed through.
ORIGINALS = {
    ("libero_10", 0): "put both the alphabet soup and the tomato sauce in the basket",
    ("libero_10", 1): "put both the cream cheese box and the butter in the basket",
    ("libero_10", 2): "turn on the stove and put the moka pot on it",
    ("libero_10", 3): "put the black bowl in the bottom drawer of the cabinet and close it",
    ("libero_10", 4): "put the white mug on the left plate and put the yellow and white mug on the right plate",
    ("libero_10", 5): "pick up the book and place it in the back compartment of the caddy",
    ("libero_10", 6): "put the white mug on the plate and put the chocolate pudding to the right of the plate",
    ("libero_10", 7): "put both the alphabet soup and the cream cheese box in the basket",
    ("libero_10", 8): "put both moka pots on the stove",
    ("libero_10", 9): "put the yellow and white mug in the microwave and close it",
}


def task_of(instruction: str):
    """The (suite, task id) whose original instruction this is. Raises for an instruction with no paraphrases."""
    for key, original in ORIGINALS.items():
        if instruction.strip() == original:
            return key
    raise ValueError("no paraphrases for the instruction %r; language perturbation covers libero_10 only"
                     % (instruction,))


def paraphrase(suite: str, task_id: int, tier: int, draw: int) -> str:
    """The paraphrase of one task at `tier`, variant chosen by `draw`. Raises for an uncovered task or tier."""
    entry = PARAPHRASES.get((suite, int(task_id)))
    if entry is None:
        raise ValueError("no paraphrases for %s task %d; language perturbation covers libero_10 only"
                         % (suite, task_id))
    if tier not in entry:
        raise ValueError("paraphrase tier must be one of %s, got %r" % (TIERS, tier))
    variants = entry[tier]
    return variants[int(draw) % len(variants)]

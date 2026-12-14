# Copyright 2026 the course project authors.
# Portions Copyright 2025 The RLinf Authors.
#
# Ported from RLinf (https://github.com/RLinf/RLinf) at commit 5f0fa979a9da2e75e73cc0f50c112f6ab8528954, licensed
# under the Apache License, Version 2.0:
#   rlinf/algorithms/advantages.py   compute_grpo_advantages
#   rlinf/algorithms/utils.py        calculate_scores
#   rlinf/workers/actor/embodied_fsdp_actor_worker.py   the filter_rewards block of the rollout batch processing
#   rlinf/envs/sim/libero/libero_env.py                 update_reset_state_ids (one reset state per group)
# NOTICE OF MODIFICATION (Apache License 2.0, Section 4(b)): this file has been modified. It works on lists of
# complete episodes instead of [T, B] grids with done flags and loss masks; with RLinf's settings (auto_reset off,
# termination and truncation both done) an episode's score is the sum of its rewards up to its first done, which is
# what these functions take. Filtered groups are dropped from the rows rather than masked; their slots still count
# in the loss denominator (rlinf_ppo.run_update, `slots`), so the gradient is RLinf's.
#
# Licensed under the Apache License, Version 2.0. You may obtain a copy of the License in the LICENSE file at the
# root of this repository or at http://www.apache.org/licenses/LICENSE-2.0
"""The GRPO pieces of RLinf's LIBERO recipe: group-relative advantages and the group reward filter.

Everything else (sampling, likelihood recompute, clipped surrogate, slot batching, per-episode loss weights, AdamW)
is shared with the PPO port in rlinf_ppo.py, as RLinf shares it. See docs/RLINF_PPO.md.
"""

from __future__ import annotations

from typing import List, Sequence

import torch


def episode_scores(episodes: Sequence[dict]) -> torch.Tensor:
    """RLinf `calculate_scores` for complete episodes: each episode's summed reward up to its end ([n] float).

    With LIBERO's sparse reward this is 1 for a solved episode and 0 otherwise.
    """
    return torch.tensor([float(sum(e["rewards"])) for e in episodes], dtype=torch.float32)


def grpo_advantages(scores: torch.Tensor, group_size: int) -> torch.Tensor:
    """RLinf `compute_grpo_advantages`: (score - group mean) / (group sample std + 1e-6), one value per episode.

    `scores` is [n_groups * group_size], groups contiguous. Every decision of an episode gets its value. There is
    no further batch normalisation (RLinf's `normalize_advantages` does not apply to the grpo estimator).
    """
    if scores.numel() % int(group_size):
        raise ValueError("%d scores do not split into groups of %d" % (scores.numel(), group_size))
    grouped = scores.float().view(-1, int(group_size))
    adv = (grouped - grouped.mean(dim=-1, keepdim=True)) / (grouped.std(dim=-1, keepdim=True) + 1e-6)
    return adv.reshape(-1)


def group_filter(scores: torch.Tensor, group_size: int, lower: float, upper: float) -> torch.Tensor:
    """RLinf's `filter_rewards`: True for each group whose mean score lies in [lower, upper] ([n_groups] bool).

    With group 8 and bounds 0.1 / 0.9 this drops exactly the groups that all failed or all succeeded, whose
    advantages are zero anyway; dropping them still matters, because their slots stay in the loss denominator.
    """
    means = scores.float().view(-1, int(group_size)).mean(dim=-1)
    return (means >= lower) & (means <= upper)


def group_state_ids(n_envs: int, group_size: int, round_index: int) -> List[int]:
    """Initial-state ids for round `round_index`, `group_size` consecutive workers per group sharing one state.

    RLinf repeats each group's reset state id over its `group_size` envs. Here group g of round r starts from state
    r * groups_per_round + g (the simulator takes it modulo the number of stored states), so the groups walk through
    all initial states in order, where RLinf draws them at random. The ids are set before every round with a zero
    reset stride: the stride walk the PPO workers use also advances on the vector env's automatic reset at an
    episode's end, so members of one group would drift apart by outcome.
    """
    if n_envs % int(group_size):
        raise ValueError("--num_envs %d is not a multiple of the group size %d" % (n_envs, group_size))
    per_round = n_envs // int(group_size)
    return [int(round_index) * per_round + i // int(group_size) for i in range(n_envs)]

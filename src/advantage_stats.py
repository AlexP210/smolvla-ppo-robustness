"""What the advantages of one collection are made of, before they are standardised.

The trainer standardises advantages over the whole batch, so the policy gradient always sees unit-scale numbers
whatever their source. With sparse success rewards most timesteps carry no reward at all, and their advantage is
then the critic's own error. These statistics say how much of the raw advantage comes from rewards and how much
from the critic, so a run whose updates are standardised noise can be told apart from one with a real signal.

The split uses the GAE recursion itself, which is linear in the rewards and the values. Running it once with the
critic's values and once with every value and the bootstrap set to zero gives the reward-driven part. The
difference between the two is the part the critic contributes. Both are computed with the trainer's own
`compute_gae`, so the decomposition matches what the trainer used.
"""

import torch

try:
    from .gae import compute_gae
except ImportError:  # run as a script from src/
    from gae import compute_gae


def _std(x: torch.Tensor) -> float:
    return float(x.float().std(unbiased=False)) if x.numel() else float("nan")


def advantage_stats(rewards, values, dones, bootstrap, adv, returns, gamma, lam_gae) -> dict:
    """Statistics of one collection's raw advantages. All tensors are environments by timesteps."""
    rewards, values, dones = rewards.float(), values.float(), dones.float()
    adv, returns = adv.float(), returns.float()
    adv_reward, _ = compute_gae(rewards, torch.zeros_like(values), dones, torch.zeros_like(bootstrap.float()),
                             gamma=gamma, lam_gae=lam_gae)
    adv_critic = adv - adv_reward
    rewarded = rewards > 0
    # Timesteps whose reward-driven advantage is nonzero: those within reach of a success through the GAE trace.
    reached = adv_reward.abs() > 1e-6
    var_ret = float(returns.var(unbiased=False))
    ev = 1.0 - float((returns - values).var(unbiased=False)) / var_ret if var_ret > 0 else float("nan")
    total_abs = float(adv.abs().sum())
    return {
        "adv_rewarded_steps": int(rewarded.sum()),
        "adv_reached_frac": float(reached.float().mean()),
        "adv_raw_mean": float(adv.mean()),
        "adv_raw_std": _std(adv),
        "adv_raw_absmax": float(adv.abs().max()),
        "adv_reward_std": _std(adv_reward),
        "adv_critic_std": _std(adv_critic),
        # Share of the batch's total |advantage| that sits on timesteps a success can reach. Low means the
        # standardised advantages are mostly the critic's error on timesteps no reward touches.
        "adv_reached_abs_share": float(adv[reached].abs().sum()) / total_abs if total_abs > 0 else float("nan"),
        "rollout_value_mean": float(values.mean()),
        "rollout_value_std": _std(values),
        "return_mean": float(returns.mean()),
        "return_std": _std(returns),
        "value_explained_var": ev,
    }

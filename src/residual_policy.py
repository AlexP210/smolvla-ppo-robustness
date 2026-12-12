"""A residual policy on top of the frozen pretrained flow policy: a = a_base + delta, delta Gaussian.

The pretrained policy samples its action chunk deterministically (every integration step on the ordinary
differential equation, from starting noise the caller supplies or the global generator draws) and is never
trained. A small network reads what the base policy saw and did, and proposes a bounded correction to the part of
the chunk the environment executes:

    x      = [executed base chunk (n x 7), proprio state (8), pooled action expert features (480)]
    mu     = scale * tanh(MLP(x))                 per executed step and action dimension
    sigma  = max(exp(log_std), min_std)           one learnable scale per executed step and action dimension
    delta  ~ N(mu, sigma) in training, delta = mu in evaluation
    action = base chunk with delta added to its first n steps, in the policy's normalised action units

The last layer of the MLP starts at zero, so mu is exactly zero and an evaluation through this policy reproduces
the pretrained policy bit for bit until the residual has been trained.

The likelihood the update needs is the Gaussian density of the stored delta, which depends only on x, delta and
the residual's parameters. Collection therefore stores x and delta in the trajectory slot (`chains`) and the
update recomputes the density from them, through `recompute_logprob_value`, without running the pretrained
policy again. ppo_step dispatches to that method when the model has one; everything else in the update (the
executed slice, the ratio, the clip, the value loss, the gradient clip, accumulation and the non finite guard) is
the same code the flow policy uses.

The critic reads the same x, never delta, so it stays a state value: delta is the action being graded, and a
critic that saw it would turn the advantage into a Q value minus itself.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

try:
    from .action_model import REQUIRED_STATE_DIM, SmolVLAConfig, SmolVLAForRLActionPrediction
    from .flow_sde import sde_sample
    from .value_head import ValueHead, compute_value_from_suffix
except ImportError:  # run as a script from src/
    from action_model import REQUIRED_STATE_DIM, SmolVLAConfig, SmolVLAForRLActionPrediction
    from flow_sde import sde_sample
    from value_head import ValueHead, compute_value_from_suffix


@dataclass
class SmolVLAResidualConfig(SmolVLAConfig):
    # Executed actions per decision the residual corrects. Must equal the run's --action_steps: it sets the output
    # width of the residual, so a checkpoint trained at one value refuses to load at another.
    residual_steps: int = 5
    # Bound on |mu| in normalised action units (the policy normalises actions to dataset mean and std).
    residual_scale: float = 0.2
    residual_init_std: float = 0.1
    residual_min_std: float = 0.02
    residual_hidden: int = 256


class ResidualHead(nn.Module):
    """mu = scale * tanh(MLP(x)) and a state independent sigma, both over (steps, action_dim)."""

    def __init__(self, input_dim: int, steps: int, action_dim: int, scale: float, init_std: float,
                 min_std: float, hidden: int = 256):
        super().__init__()
        if not (scale > 0 and init_std > 0 and 0 < min_std <= init_std):
            raise ValueError("residual scale %r, init_std %r and min_std %r must be positive with min_std <= "
                             "init_std" % (scale, init_std, min_std))
        self.steps, self.action_dim = int(steps), int(action_dim)
        out = self.steps * self.action_dim
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, out),
        )
        # Zero readout: mu is exactly zero at the start, so the policy starts as the pretrained one.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.log_std = nn.Parameter(torch.full((self.steps, self.action_dim), math.log(init_std)))
        # Buffers, not attributes, so a checkpoint carries the bound it was trained under.
        self.register_buffer("scale", torch.tensor(float(scale)))
        self.register_buffer("min_log_std", torch.tensor(math.log(min_std)))

    def dist(self, x: torch.Tensor):
        """Mean and scale, in float32 whatever autocast context the caller is in.

        Collection runs under bf16 autocast and the update does not; computing both in float32 keeps the stored
        and recomputed densities identical, so the first update's ratio is exactly one.
        """
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            mu = self.scale * torch.tanh(self.net(x)).view(-1, self.steps, self.action_dim)
            log_std = torch.clamp(self.log_std, min=float(self.min_log_std))
            std = log_std.exp().expand_as(mu)
        return mu, std

    @staticmethod
    def log_prob(delta: torch.Tensor, mu: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        """Element wise Gaussian log density, shape (batch, steps, action_dim)."""
        z = (delta.float() - mu) / std
        return -0.5 * z * z - std.log() - 0.5 * math.log(2 * math.pi)


class SmolVLAResidualPolicy(SmolVLAForRLActionPrediction):
    """The frozen pretrained policy plus a Gaussian residual on the executed actions."""

    def __init__(self, config: SmolVLAResidualConfig):
        super().__init__(config)
        self.residual_steps = int(config.residual_steps)
        if not 1 <= self.residual_steps <= self.action_chunk:
            raise ValueError("residual_steps %d must be between 1 and the chunk length %d"
                             % (self.residual_steps, self.action_chunk))
        self.feature_dim = int(self.flow_model.action_out_proj.in_features)
        self.residual_input_dim = self.residual_steps * self.action_env_dim + REQUIRED_STATE_DIM + self.feature_dim
        self.residual_head = ResidualHead(
            self.residual_input_dim, self.residual_steps, self.action_env_dim, scale=config.residual_scale,
            init_std=config.residual_init_std, min_std=config.residual_min_std, hidden=config.residual_hidden)
        # The critic reads the residual's input rather than the expert features alone.
        self.value_head = ValueHead(input_dim=self.residual_input_dim, layernorm=config.value_head_layernorm,
                                    bias_last=config.value_head_popart)
        self.value_head.popart = bool(config.value_head_popart)

    # ------------------------------------------------------------------------------------------------------

    def _value(self, x: torch.Tensor) -> torch.Tensor:
        """State value of x, through the same de normalisation the flow critic uses; shape (batch,)."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            return compute_value_from_suffix(self.value_head, x.float()[:, None, :], detach_critic_input=True)

    def _split(self, chains: torch.Tensor):
        flat = chains[:, 0]
        return flat[:, :self.residual_input_dim], flat[:, self.residual_input_dim:].view(
            -1, self.residual_steps, self.action_env_dim)

    @torch.no_grad()
    def base_chunk(self, env_obs: dict, noise=None):
        """The pretrained policy's deterministic chunk, its pooled expert features and the padded state."""
        images, img_masks, lang_tokens, lang_masks, state, _ = self.prep_inputs(env_obs)
        if noise is None:
            noise = self.flow_model.sample_noise(
                (state.shape[0], self.lerobot_cfg.chunk_size, self.lerobot_cfg.max_action_dim), state.device)
        prefix_pad_masks, past_key_values, _ = self.build_prefix_cache(
            images, img_masks, lang_tokens, lang_masks, state)
        # value_fn is the sampler's hook for per step features: returning the token mean of the captured expert
        # features makes the sampler's step average of "values" the step average of the features themselves.
        out = sde_sample(
            velocity_fn=self.make_velocity_fn(prefix_pad_masks, past_key_values),
            noise=noise, num_steps=self.lerobot_cfg.num_steps, noise_method="flow_ode", noise_level=0.0,
            action_chunk=self.action_chunk, action_env_dim=self.action_env_dim, mode="eval",
            value_fn=lambda suffix_out: suffix_out.float().mean(dim=1))
        features = out["prev_values"][:, 0]
        return out["actions"], features, state

    def residual_input(self, actions: torch.Tensor, features: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        executed = actions[:, :self.residual_steps, :self.action_env_dim].float().flatten(start_dim=1)
        return torch.cat([executed, state[:, :REQUIRED_STATE_DIM].float(), features.float()], dim=-1)

    @torch.no_grad()
    def sample_actions(self, env_obs: dict, mode: str = "eval", noise=None) -> dict:
        actions, features, state = self.base_chunk(env_obs, noise=noise)
        x = self.residual_input(actions, features, state)
        mu, std = self.residual_head.dist(x)
        delta = mu + std * torch.randn_like(mu) if mode == "train" else mu
        logp = ResidualHead.log_prob(delta, mu, std)
        corrected = actions.clone()
        corrected[:, :self.residual_steps, :self.action_env_dim] += delta.to(corrected.dtype)
        bsize = x.shape[0]
        return {
            "actions": corrected,
            # One trajectory slot per decision: [x, delta]. Shape (batch, 1, input_dim + steps * action_dim).
            "chains": torch.cat([x, delta.flatten(start_dim=1)], dim=-1)[:, None, :],
            "prev_logprobs": logp,
            "prev_values": self._value(x)[:, None],
            "denoise_inds": torch.zeros(bsize, int(self.lerobot_cfg.num_steps), dtype=torch.long),
        }

    def recompute_logprob_value(self, env_obs, chains, denoise_inds):
        """The stored delta's density and the state value under the current parameters, with gradients.

        Shapes match the flow surface: log probabilities (batch, 1, steps, action_dim), values (batch, 1).
        """
        x, delta = self._split(chains)
        mu, std = self.residual_head.dist(x)
        return ResidualHead.log_prob(delta, mu, std)[:, None], self._value(x)[:, None]

# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""Chunk critic for best-of-N steering: an ensemble of MLPs on [prefix features, state, action chunk].

Target for a stored decision (s, a, r_h, s'):

    y = r_h + gamma^h * (1 - terminal) * mean_k Q_targ,k(s', a*),   a* = argmax_n mean_k Q_online,k(s', a'_n)

where a'_n are the N candidates that were on offer at s' and stored with the row, so the target needs no policy
run. `r_h` is the discounted reward sum inside the executed chunk (the caller folds it). Only a true success sets
`terminal`; a time-limit truncation leaves it 0 and the target bootstraps. The target network follows the online
network by Polyak averaging. An optional Monte Carlo floor (Cal-QL style) lifts the target to the observed return.
"""

from __future__ import annotations

import copy
import math
import os
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class EnsembleMLP(nn.Module):
    """K independent MLPs evaluated together with batched matmuls. Input [B, in] or [K, B, in]; output [K, B]."""

    def __init__(self, in_dim: int, k: int = 5, hidden: int = 512, layers: int = 4):
        super().__init__()
        self.k, self.hidden, self.layers = int(k), int(hidden), int(layers)
        dims = [int(in_dim)] + [self.hidden] * self.layers
        self.w = nn.ParameterList()
        self.b = nn.ParameterList()
        self.g = nn.ParameterList()
        self.beta = nn.ParameterList()
        for din, dout in zip(dims[:-1], dims[1:]):
            bound = 1.0 / math.sqrt(din)
            self.w.append(nn.Parameter(torch.empty(self.k, din, dout).uniform_(-bound, bound)))
            self.b.append(nn.Parameter(torch.zeros(self.k, 1, dout)))
            self.g.append(nn.Parameter(torch.ones(self.k, 1, dout)))
            self.beta.append(nn.Parameter(torch.zeros(self.k, 1, dout)))
        bound = 1.0 / math.sqrt(self.hidden)
        self.w_out = nn.Parameter(torch.empty(self.k, self.hidden, 1).uniform_(-bound, bound) * 0.1)
        self.b_out = nn.Parameter(torch.zeros(self.k, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.unsqueeze(0).expand(self.k, -1, -1) if x.dim() == 2 else x
        for w, b, g, beta in zip(self.w, self.b, self.g, self.beta):
            h = torch.baddbmm(b, h, w)
            h = F.relu(F.layer_norm(h, (self.hidden,)) * g + beta)
        return torch.baddbmm(self.b_out, h, self.w_out).squeeze(-1)


class QCritic:
    def __init__(self, feature_dim: int, state_dim: int, chunk_h: int, act_dim: int = 7, k: int = 5,
                 hidden: int = 512, layers: int = 4, lr: float = 3e-4, gamma: float = 0.99, tau: float = 0.005,
                 mc_floor: bool = False, lcb_beta: float = 0.0, grad_clip: float = 10.0, device="cpu"):
        self.cfg = dict(feature_dim=int(feature_dim), state_dim=int(state_dim), chunk_h=int(chunk_h),
                        act_dim=int(act_dim), k=int(k), hidden=int(hidden), layers=int(layers))
        self.chunk_h, self.act_dim, self.feature_dim = int(chunk_h), int(act_dim), int(feature_dim)
        self.gamma, self.tau, self.mc_floor = float(gamma), float(tau), bool(mc_floor)
        self.lcb_beta, self.grad_clip = float(lcb_beta), float(grad_clip)
        self.device = torch.device(device)
        in_dim = feature_dim + state_dim + chunk_h * act_dim
        self.online = EnsembleMLP(in_dim, k, hidden, layers).to(self.device)
        self.target = copy.deepcopy(self.online).requires_grad_(False)
        self.opt = torch.optim.Adam(self.online.parameters(), lr=lr)

    # evaluation -------------------------------------------------------------------------------------------

    def _inputs(self, feat, state, chunk) -> torch.Tensor:
        feat = F.layer_norm(feat.to(self.device, torch.float32), (self.feature_dim,))
        flat = chunk.to(self.device, torch.float32).reshape(chunk.shape[0], -1)
        return torch.cat([feat, state.to(self.device, torch.float32), flat], dim=-1)

    def q(self, feat, state, chunk, target: bool = False) -> torch.Tensor:
        """[K, B] values of one chunk per row."""
        net = self.target if target else self.online
        return net(self._inputs(feat, state, chunk))

    def q_cands(self, feat, state, cands, target: bool = False) -> torch.Tensor:
        """[K, B, N] values of every candidate at each row's state."""
        b, n = cands.shape[0], cands.shape[1]
        f = feat[:, None].expand(b, n, feat.shape[-1]).reshape(b * n, -1)
        s = state[:, None].expand(b, n, state.shape[-1]).reshape(b * n, -1)
        q = self.q(f, s, cands.reshape(b * n, *cands.shape[2:]), target=target)
        return q.reshape(q.shape[0], b, n)

    def score(self, q_kbn: torch.Tensor) -> torch.Tensor:
        """Ranking score [B, N]: ensemble mean, minus lcb_beta ensemble std when pessimism is on."""
        s = q_kbn.mean(0)
        if self.lcb_beta:
            s = s - self.lcb_beta * q_kbn.std(0)
        return s

    @torch.no_grad()
    def select(self, feat, state, cands):
        """Argmax candidate per row with the online critic. Returns idx [B] and a dict of diagnostics."""
        q = self.q_cands(feat, state, cands)
        score = self.score(q)
        idx = score.argmax(dim=1)
        info = {"q_spread": float(score.std(dim=1).mean()), "ens_std": float(q.std(0).mean()),
                "q_best": float(score.max(dim=1).values.mean()),
                "q_gain": float((score.max(dim=1).values - score[:, 0]).mean()), "q_mean": float(score.mean())}
        return idx, info

    # learning ---------------------------------------------------------------------------------------------

    @torch.no_grad()
    def td_target(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        nf, ns, nc = batch["next_feat"], batch["next_state"], batch["next_cands"]
        a_star = self.score(self.q_cands(nf, ns, nc)).argmax(dim=1)
        rows = torch.arange(nc.shape[0], device=nc.device)
        q_next = self.q(nf, ns, nc[rows, a_star], target=True).mean(0)
        rew, term = batch["rew"].to(self.device), batch["term"].to(self.device)
        y = rew + (self.gamma ** self.chunk_h) * (1.0 - term) * q_next
        if self.mc_floor and "mc" in batch:
            y = torch.where(batch["has_mc"].to(self.device), torch.maximum(y, batch["mc"].to(self.device)), y)
        return y

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        batch = {k: v.to(self.device) for k, v in batch.items()}
        y = self.td_target(batch)
        rows = torch.arange(y.shape[0], device=self.device)
        chunk = batch["cands"][rows, batch["idx"]]
        q = self.q(batch["feat"], batch["state"], chunk)
        loss = F.mse_loss(q, y[None].expand_as(q))
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip)
        self.opt.step()
        self.polyak()
        return {"td_loss": float(loss.detach()), "q_mean": float(q.detach().mean()), "target_mean": float(y.mean()),
                "ens_std_sa": float(q.detach().std(0).mean()), "grad_norm": float(gnorm)}

    @torch.no_grad()
    def polyak(self) -> None:
        for pt, po in zip(self.target.parameters(), self.online.parameters()):
            pt.mul_(1.0 - self.tau).add_(po.detach(), alpha=self.tau)

    # persistence ------------------------------------------------------------------------------------------

    def state_dict(self) -> dict:
        return {"cfg": self.cfg, "online": self.online.state_dict(), "target": self.target.state_dict(),
                "opt": self.opt.state_dict(), "gamma": self.gamma, "tau": self.tau}

    def load_state_dict(self, sd: dict) -> None:
        self.online.load_state_dict(sd["online"])
        self.target.load_state_dict(sd["target"])
        if "opt" in sd:
            self.opt.load_state_dict(sd["opt"])

    def save(self, path: str) -> None:
        tmp = path + ".tmp"
        torch.save(self.state_dict(), tmp)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str, device="cpu", **overrides) -> "QCritic":
        sd = torch.load(path, map_location="cpu", weights_only=False)
        kw = dict(sd["cfg"], gamma=sd.get("gamma", 0.99), tau=sd.get("tau", 0.005), device=device)
        kw.update(overrides)
        c = cls(**kw)
        c.load_state_dict(sd)
        return c

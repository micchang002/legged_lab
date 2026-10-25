# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""AMP discriminators, ported from ``WM_loco/wmp_go2/motion.py``.

- :class:`WMPAMP`: least-squares discriminator over normalized transitions, with policy replay and an optional shared
  PPO optimizer.
- :class:`ConditionalAMP`: the same discriminator, also given the one-hot motion class of each transition, so that
  e.g. a gap crossing is judged against the gap clips and a stair climb against the stair clips.

This module has no simulator dependencies.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .motion import CSVMotionLibrary


class RunningMoments(nn.Module):
    """Shared per-frame normalization for both frames of a transition, matching WM_loco."""

    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x):
        delta = x.mean(0) - self.mean
        total = self.count + len(x)
        m2 = self.var * self.count + x.var(0, unbiased=False) * len(x) + delta.square() * self.count * len(x) / total
        self.mean.add_(delta * len(x) / total)
        self.var.copy_(m2 / total)
        self.count.copy_(total)

    def forward(self, x):
        return ((x - self.mean) / (self.var + 1e-5).sqrt()).clamp(-10, 10)


class WMPAMP:
    """Least-squares discriminator with policy replay and an optional shared PPO optimizer."""

    cond_dim = 0
    """Width of an extra (unnormalized) conditioning input appended to the transition; used by subclasses."""

    def __init__(self, motion, cfg, device, optimizer=None):
        self.motion, self.cfg = motion, cfg
        if cfg["replay_size"] <= 0 or cfg["batch_size"] <= 0:
            raise ValueError("AMP replay_size and batch_size must be positive")
        self.dim = motion.obs_dim
        layers = []
        input_dim = 2 * self.dim + self.cond_dim
        for hidden_dim in cfg["discriminator_hidden_dims"]:
            layers.extend((nn.Linear(input_dim, hidden_dim), nn.ReLU()))
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        self.net = nn.Sequential(*layers)
        self.net.to(device)
        self.norm = RunningMoments(self.dim).to(device)
        self.shared_optimizer = optimizer is not None
        if self.shared_optimizer:
            self.optimizer = optimizer
            self.optimizer.add_param_group(
                {"params": self.net.parameters(), "lr": optimizer.param_groups[0]["lr"], "weight_decay": 1e-4}
            )
        else:
            self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg["learning_rate"], weight_decay=1e-4)
        self.replay = torch.empty(cfg["replay_size"], 2 * self.dim, device=device)
        self.pos = self.size = 0

    def normalized(self, pair):
        return self.norm(pair.reshape(-1, self.dim)).reshape(-1, 2 * self.dim)

    @torch.no_grad()
    def reward(self, pairs):
        score = self.net(self.normalized(pairs)).squeeze(-1)
        return self.cfg["coefficient"] * self.motion.dt * (1 - 0.25 * (score - 1).square()).clamp_min(0)

    def store_transitions(self, pairs):
        """Add the rollout to replay once, independently of the number of optimization steps."""
        pairs = pairs.detach()
        if len(pairs) > len(self.replay):
            pairs = pairs[-len(self.replay) :]
        ids = (self.pos + torch.arange(len(pairs), device=pairs.device)) % len(self.replay)
        self.replay[ids] = pairs
        self.pos = (self.pos + len(pairs)) % len(self.replay)
        self.size = min(self.size + len(pairs), len(self.replay))

    def compute_loss(self):
        """Sample a replay/expert batch and return the differentiable discriminator loss."""
        n = min(self.cfg["batch_size"], self.size)
        expert = self.motion.sample(n)
        policy = self.replay[torch.randint(self.size, (n,), device=self.replay.device)]
        self.norm.update(torch.cat((expert, policy), 0).reshape(-1, self.dim))
        expert = self.normalized(expert).detach().requires_grad_(True)
        pred_expert = self.net(expert)
        pred_policy = self.net(self.normalized(policy))
        grad = torch.autograd.grad(pred_expert.sum(), expert, create_graph=True)[0]
        penalty = self.cfg["gradient_penalty"] * grad.square().sum(-1).mean()
        loss = 0.5 * ((pred_expert - 1).square().mean() + (pred_policy + 1).square().mean()) + penalty
        return loss, {"amp_discriminator": loss.item(), "amp_gradient_penalty": penalty.item()}

    def update(self, pairs):
        """Perform the standalone AMP update (used when the discriminator has its own optimizer)."""
        if self.shared_optimizer:
            raise RuntimeError("Shared AMP must be updated inside the PPO optimizer step")
        self.store_transitions(pairs)
        loss, metrics = self.compute_loss()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return metrics

    def state_dict(self):
        # As in WM_loco, resume restores learning state and starts a fresh replay.
        state = {
            "discriminator": self.net.state_dict(),
            "normalizer": self.norm.state_dict(),
        }
        # A shared optimizer is saved once by PPO, including its discriminator parameter group.
        if not self.shared_optimizer:
            state["optimizer"] = self.optimizer.state_dict()
        return state

    def load_state_dict(self, state, *, load_optimizer=True, strict=True):
        self.net.load_state_dict(state["discriminator"], strict=strict)
        self.norm.load_state_dict(state["normalizer"], strict=strict)
        if load_optimizer and not self.shared_optimizer:
            self.optimizer.load_state_dict(state["optimizer"])
        self.pos = self.size = 0


class ConditionalAMP(WMPAMP):
    """:class:`WMPAMP` whose discriminator also sees the one-hot motion class of each transition.

    Expert transitions are labelled with the class of their clip, policy transitions with the class of the robot's
    terrain. Each discriminator batch draws expert transitions with the same class mix as the policy batch. The one-hot
    is appended after the (normalized) transition and is not normalized. The gradient penalty is taken w.r.t. the
    transition only.
    """

    def __init__(self, motion: CSVMotionLibrary, cfg, device, optimizer=None):
        self.cond_dim = motion.num_classes
        super().__init__(motion, cfg, device, optimizer)
        self.class_names = motion.class_names
        self.replay_class = torch.zeros(cfg["replay_size"], dtype=torch.long, device=device)
        self._class_reward_sum = torch.zeros(self.cond_dim, device=device)
        self._class_count = torch.zeros(self.cond_dim, device=device)

    def _score(self, normalized_pairs, class_ids):
        one_hot = F.one_hot(class_ids, self.cond_dim).to(normalized_pairs.dtype)
        return self.net(torch.cat((normalized_pairs, one_hot), -1))

    @torch.no_grad()
    def reward(self, pairs, class_ids):
        score = self._score(self.normalized(pairs), class_ids).squeeze(-1)
        style = self.cfg["coefficient"] * self.motion.dt * (1 - 0.25 * (score - 1).square()).clamp_min(0)
        self._class_reward_sum.index_add_(0, class_ids, style)
        self._class_count.index_add_(0, class_ids, torch.ones_like(style))
        return style

    def pop_class_rewards(self):
        """Mean style reward per motion class since the last call (classes without robots are left out)."""
        metrics = {
            f"amp_reward_{name}": (self._class_reward_sum[i] / self._class_count[i]).item()
            for i, name in enumerate(self.class_names)
            if self._class_count[i] > 0
        }
        self._class_reward_sum.zero_()
        self._class_count.zero_()
        return metrics

    def store_transitions(self, pairs, class_ids):
        pairs, class_ids = pairs.detach(), class_ids.detach()
        if len(pairs) > len(self.replay):
            pairs, class_ids = pairs[-len(self.replay) :], class_ids[-len(self.replay) :]
        ids = (self.pos + torch.arange(len(pairs), device=pairs.device)) % len(self.replay)
        self.replay[ids] = pairs
        self.replay_class[ids] = class_ids
        self.pos = (self.pos + len(pairs)) % len(self.replay)
        self.size = min(self.size + len(pairs), len(self.replay))

    def compute_loss(self):
        """Discriminator loss on a replay batch and an expert batch with the same class mix."""
        n = min(self.cfg["batch_size"], self.size)
        ids = torch.randint(self.size, (n,), device=self.replay.device)
        policy, class_ids = self.replay[ids], self.replay_class[ids]
        expert = self.motion.sample(n, class_ids)
        self.norm.update(torch.cat((expert, policy), 0).reshape(-1, self.dim))
        expert = self.normalized(expert).detach().requires_grad_(True)
        pred_expert = self._score(expert, class_ids)
        pred_policy = self._score(self.normalized(policy), class_ids)
        grad = torch.autograd.grad(pred_expert.sum(), expert, create_graph=True)[0]
        penalty = self.cfg["gradient_penalty"] * grad.square().sum(-1).mean()
        loss = 0.5 * ((pred_expert - 1).square().mean() + (pred_policy + 1).square().mean()) + penalty
        return loss, {"amp_discriminator": loss.item(), "amp_gradient_penalty": penalty.item()}

    def update(self, pairs, class_ids):
        if self.shared_optimizer:
            raise RuntimeError("Shared AMP must be updated inside the PPO optimizer step")
        self.store_transitions(pairs, class_ids)
        loss, metrics = self.compute_loss()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return metrics

    def state_dict(self):
        return {**super().state_dict(), "class_names": list(self.class_names)}

    def load_state_dict(self, state, *, load_optimizer=True, strict=True):
        saved = state.get("class_names")
        if saved is not None and list(saved) != list(self.class_names):
            raise ValueError(f"Checkpoint AMP motion classes {saved} differ from the configured {self.class_names}")
        super().load_state_dict(state, load_optimizer=load_optimizer, strict=strict)

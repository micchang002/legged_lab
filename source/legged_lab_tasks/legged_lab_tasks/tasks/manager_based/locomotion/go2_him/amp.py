# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""AMP motion features and discriminator ported from ``WM_loco/wmp_go2/motion.py``.

The default clips are Go2 motions generated in MuJoCo by WM_loco
(scripts/generate_mujoco_gaits.py, Kp 40 / Kd 1 joint PD): 0.5 m gap hops, 0.45 m
climb hops, flat trot and stair trot, stored in FR, FL, RR, RL order with JointNames.
AMP uses joint angles and body/joint velocities; it excludes foot positions and root height.
This module has no simulator dependencies.
"""

import json
import math
from pathlib import Path

import torch
from torch import nn

MOTION_JOINTS = [f"{leg}_{joint}_joint" for leg in ("FR", "FL", "RR", "RL") for joint in ("hip", "thigh", "calf")]
# Resolved from this file rather than ``legged_lab_tasks.data``, which would import the package (and the simulator).
DEFAULT_MOTION_DIR = str(Path(__file__).resolve().parents[4] / "data" / "motions" / "go2_him")


def motion_observation(data, joint_ids):
    """30 values: absolute joint angles, body linear/angular velocity, joint velocity."""
    return torch.cat(
        (data.joint_pos[:, joint_ids], data.root_lin_vel_b, data.root_ang_vel_b, data.joint_vel[:, joint_ids]), -1
    )


class MotionLibrary:
    """Weighted, linearly interpolated transitions at the environment's control interval."""

    obs_dim = 30

    def __init__(self, directory, device, dt=0.02, joint_names=MOTION_JOINTS):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("AMP control interval must be positive and finite")
        self.dt, self.device = dt, device
        self.clips, self.durations, weights = [], [], []
        self.paths = sorted(Path(directory).expanduser().glob("*.txt"))
        if not self.paths:
            raise ValueError(f"No AMP .txt motions found in {directory}")
        for path in self.paths:
            data = json.loads(path.read_text())
            frames = torch.tensor(data["Frames"], device=device, dtype=torch.float32)
            if frames.ndim != 2 or frames.shape[1] < 49 or not torch.isfinite(frames).all():
                raise ValueError(f"Invalid AMP frames: {path}")
            if "JointNames" in data and data["JointNames"] != list(joint_names):
                raise ValueError(f"AMP joint order must be {list(joint_names)}: {path}")
            frame_dt, weight = float(data["FrameDuration"]), float(data["MotionWeight"])
            if not math.isfinite(frame_dt) or frame_dt <= 0 or (len(frames) - 1) * frame_dt <= dt:
                raise ValueError(f"Invalid duration or motion too short: {path}")
            if not math.isfinite(weight) or weight < 0:
                raise ValueError(f"Invalid MotionWeight: {path}")
            self.clips.append(torch.cat((frames[:, 7:19], frames[:, 31:49]), -1))
            self.durations.append(frame_dt)
            weights.append(weight)
        if sum(weights) <= 0:
            raise ValueError("At least one AMP motion must have positive weight")
        self.weights = torch.tensor(weights, device=device, dtype=torch.float32)

    def sample(self, count, clip_ids=None):
        """``count`` transitions from weighted random clips, or from the given ``clip_ids`` (one per transition)."""
        if clip_ids is None:
            clip_ids = torch.multinomial(self.weights, count, replacement=True)
        result = torch.empty(count, 2 * self.obs_dim, device=self.device)
        for i, (frames, dt) in enumerate(zip(self.clips, self.durations)):
            mask = clip_ids == i
            n = int(mask.sum())
            t = torch.rand(n, device=self.device) * ((len(frames) - 1) * dt - self.dt)
            pair = []
            for offset in (0, self.dt):
                index = (t + offset) / dt
                lo = index.long().clamp(max=len(frames) - 2)
                blend = (index - lo).unsqueeze(-1)
                pair.append(torch.lerp(frames[lo], frames[lo + 1], blend))
            result[mask] = torch.cat(pair, -1)
        return result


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
        for hidden_dim in cfg.get("discriminator_hidden_dims", [1024, 512]):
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
        """Perform the standalone AMP update used by the default Go2 configuration."""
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

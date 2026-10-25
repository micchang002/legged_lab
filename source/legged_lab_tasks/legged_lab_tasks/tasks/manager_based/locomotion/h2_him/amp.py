# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Motion-class-conditioned AMP for the H2, with reference motions read from soma-retargeter CSV exports.

The normalizer, transition sampling and least-squares discriminator are shared with the Go2 HIM task
(``go2_him/amp.py``). Here every reference clip carries a motion class (``walk_forward``, ``stair_up``,
``cross_gap``, ...), and the discriminator sees the one-hot of that class next to the transition. Robots are labelled
with the class that matches the terrain column they are on (:data:`AMP_TERRAIN_CLASSES`, see ``amp_env.py``), so the
discriminator judges a gap crossing against the gap clips, a stair climb against the stair clips, and so on, instead
of against a mix of all clips. Each discriminator batch draws expert transitions with the same class mix as the
policy batch.

A soma-retargeter CSV row is ``Frame, root_translate{X,Y,Z} [cm], root_rotate{X,Y,Z} [deg, extrinsic xyz], <joint>
[deg] ...`` (see ``soma_retargeter/io/csv.py``). It stores no velocities and no frame rate, so velocities are
finite-differenced here at ``fps`` (the source BVH frame rate).

AMP features per frame (``obs_dim = 2 * 18 + 6 = 42``): absolute angles of the 18 actioned joints, root linear/angular
velocity in the root frame, joint velocities -- the same layout as ``go2_him.amp.motion_observation``. The waist, head,
shoulder yaw and wrists are locked at 0 in the environment, so they are left out.
"""

import csv
import math
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.nn import functional as F

from legged_lab_tasks.data import DATA_DIR

from ..go2_him.amp import WMPAMP, MotionLibrary

AMP_MOTION_JOINTS = [
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in (
        "hip_pitch",
        "hip_roll",
        "hip_yaw",
        "knee",
        "ankle_pitch",
        "ankle_roll",
        "shoulder_pitch",
        "shoulder_roll",
        "elbow",
    )
]

AMP_MOTION_DIR = str(DATA_DIR / "motions" / "h2_retarget")
AMP_MOTION_FILES = {
    "walk_forward": [f"{AMP_MOTION_DIR}/walk_forward.csv"],
    "stair_up": [f"{AMP_MOTION_DIR}/stair_up.csv"],
    "cross_gap": [f"{AMP_MOTION_DIR}/cross_gap.csv"],
}
"""Reference clips per motion class. The key order is the one-hot order."""

AMP_MOTION_CLASSES = list(AMP_MOTION_FILES)

H1_TERRAIN_MOTION_CLASSES = ["walk_forward", "stair_up"]
"""Motion classes (one-hot order) of the H1-terrain task: its terrain has no gaps, so ``cross_gap`` is left out."""

AMP_TERRAIN_CLASSES = {
    "rough_slope_up": "walk_forward",
    "rough_slope_down": "walk_forward",
    "stairs_up": "stair_up",
    "stairs_down": "walk_forward",  # no stair-descent clip; plain walking is the closer style
    "discrete": "walk_forward",
    "gap": "cross_gap",
    "continuous_gap": "cross_gap",
    "bream": "cross_gap",
    "stairs_cliff": "stair_up",
    "stepping_one_bridge": "walk_forward",
    "rough_flat": "walk_forward",
}
"""Motion class of each sub-terrain of ``terrains.py``. Terrains not listed use :data:`AMP_DEFAULT_CLASS`."""

AMP_DEFAULT_CLASS = "walk_forward"
"""Motion class of robots on unlisted terrains or without a terrain curriculum (e.g. the flat task)."""

DEFAULT_MOTION_FPS = 30.0  # kimodo/outputs/h2_*.bvh: Frame Time 1/30 s


def load_retarget_csv(path, fps, joint_names):
    """Per-frame AMP features ``[joint_pos, root_lin_vel_b, root_ang_vel_b, joint_vel]`` of one CSV clip."""
    with open(path, newline="") as f:
        header = next(csv.reader(f))
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    missing = [name for name in joint_names if name not in header]
    if missing:
        raise ValueError(f"AMP joints {missing} not in {path}")
    if len(data) < 3 or not np.isfinite(data).all():
        raise ValueError(f"Invalid AMP frames: {path}")
    dt = 1.0 / fps
    pos = data[:, 1:4] * 0.01
    rot = Rotation.from_euler("xyz", data[:, 4:7], degrees=True)
    joint_pos = np.deg2rad(data[:, [header.index(name) for name in joint_names]])
    # Central differences inside the clip, one-sided at the ends.
    lin_vel_w = np.gradient(pos, dt, axis=0)
    ang_vel_w = np.empty_like(pos)
    ang_vel_w[1:-1] = (rot[2:] * rot[:-2].inv()).as_rotvec() / (2 * dt)
    ang_vel_w[0] = (rot[1] * rot[0].inv()).as_rotvec() / dt
    ang_vel_w[-1] = (rot[-1] * rot[-2].inv()).as_rotvec() / dt
    lin_vel_b = rot.inv().apply(lin_vel_w)
    ang_vel_b = rot.inv().apply(ang_vel_w)
    joint_vel = np.gradient(joint_pos, dt, axis=0)
    return np.concatenate((joint_pos, lin_vel_b, ang_vel_b, joint_vel), -1)


class CSVMotionLibrary(MotionLibrary):
    """soma-retargeter CSV clips grouped by motion class, sampled like :class:`go2_him.amp.MotionLibrary`.

    Clips are equally weighted within a class. Without class ids, :meth:`sample` draws clips with equal weight.
    """

    def __init__(self, files, device, fps=DEFAULT_MOTION_FPS, dt=0.02, joint_names=AMP_MOTION_JOINTS,
                 class_names=None):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("AMP control interval must be positive and finite")
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("AMP motion fps must be positive and finite")
        self.dt, self.device = dt, device
        self.obs_dim = 2 * len(joint_names) + 6
        if not isinstance(files, dict):
            files = {"default": list(files)}
        self.class_names = list(class_names) if class_names is not None else list(files)
        if set(self.class_names) != set(files):
            raise ValueError(f"AMP motion classes {sorted(files)} do not match the expected {self.class_names}")
        self.num_classes = len(self.class_names)
        self.paths, self.clips, self.durations, clip_class = [], [], [], []
        for class_id, name in enumerate(self.class_names):
            if not files[name]:
                raise ValueError(f"No AMP motion files for class '{name}'")
            for path in files[name]:
                path = Path(path).expanduser()
                frames = load_retarget_csv(path, fps, list(joint_names))
                if (len(frames) - 1) / fps <= dt:
                    raise ValueError(f"Motion too short: {path}")
                self.paths.append(path)
                self.clips.append(torch.tensor(frames, device=device, dtype=torch.float32))
                self.durations.append(1.0 / fps)
                clip_class.append(class_id)
        self.weights = torch.ones(len(self.clips), device=device)
        self.clip_class = torch.tensor(clip_class, device=device)

    def sample(self, count, class_ids=None):
        """``count`` transitions; with ``class_ids`` (one per transition), each from a clip of that class."""
        if class_ids is None:
            return super().sample(count)
        clip_ids = torch.empty(count, dtype=torch.long, device=self.device)
        for class_id in range(self.num_classes):
            mask = class_ids == class_id
            n = int(mask.sum())
            if n:
                candidates = (self.clip_class == class_id).nonzero().squeeze(-1)
                clip_ids[mask] = candidates[torch.multinomial(self.weights[candidates], n, replacement=True)]
        return super().sample(count, clip_ids)


class ConditionalAMP(WMPAMP):
    """:class:`WMPAMP` whose discriminator also sees the one-hot motion class of each transition.

    Expert transitions are labelled with the class of their clip, policy transitions with the class of the robot's
    terrain. The one-hot is appended after the (normalized) transition and is not normalized. The gradient penalty
    is taken w.r.t. the transition only.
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

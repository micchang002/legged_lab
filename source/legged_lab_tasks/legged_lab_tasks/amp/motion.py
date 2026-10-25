# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""AMP reference motions: per-frame features and libraries that sample consecutive transitions.

The AMP feature of a frame is ``[joint_pos (J), root_lin_vel_b (3), root_ang_vel_b (3), joint_vel (J)]``: absolute
joint angles, root-frame body velocities and joint velocities; it excludes foot positions and root height.

- :class:`MotionLibrary` reads WM_loco / WMP ``.txt`` clips (61-column frames), ported from
  ``WM_loco/wmp_go2/motion.py``.
- :class:`CSVMotionLibrary` reads soma-retargeter ``.csv`` clips grouped by motion class.

This module has no simulator dependencies.
"""

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation


def motion_observation(data, joint_ids):
    """AMP feature of the current state: absolute joint angles, body linear/angular velocity, joint velocity."""
    return torch.cat(
        (data.joint_pos[:, joint_ids], data.root_lin_vel_b, data.root_ang_vel_b, data.joint_vel[:, joint_ids]), -1
    )


class MotionLibrary:
    """Weighted, linearly interpolated transitions of WM_loco ``.txt`` clips at the environment's control interval.

    The clips hold 12 leg joints; when a clip stores ``JointNames``, they must equal ``joint_names``.
    """

    obs_dim = 30

    def __init__(self, directory, device, joint_names, dt=0.02):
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


def load_retarget_csv(path, fps, joint_names):
    """Per-frame AMP features ``[joint_pos, root_lin_vel_b, root_ang_vel_b, joint_vel]`` of one soma-retargeter CSV.

    A row is ``Frame, root_translate{X,Y,Z} [cm], root_rotate{X,Y,Z} [deg, extrinsic xyz], <joint> [deg] ...`` (see
    ``soma_retargeter/io/csv.py``). The CSV stores no velocities and no frame rate, so velocities are
    finite-differenced at ``fps`` (the source BVH frame rate).
    """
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
    """soma-retargeter CSV clips grouped by motion class, sampled like :class:`MotionLibrary`.

    ``files`` maps each motion class to its clips (or is a plain list of clips, one class). Clips are equally weighted
    within a class. Without class ids, :meth:`sample` draws clips with equal weight.
    """

    def __init__(self, files, device, joint_names, fps, dt=0.02, class_names=None):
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

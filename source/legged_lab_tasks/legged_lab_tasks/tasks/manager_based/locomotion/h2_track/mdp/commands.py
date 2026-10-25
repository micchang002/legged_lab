# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Reference-motion command for whole-body motion tracking (after BeyondMimic's ``MotionCommand``).

The reference is a ``.npz`` made by ``scripts/tools/h2_csv_to_npz.py`` at the control rate: joint positions and
velocities and the world pose and velocity of every robot body, per frame. Each env plays the clip from a frame drawn
at reset (reference state initialization: the robot is placed in the reference state of that frame) and advances one
frame per control step; the episode ends at the last frame (see ``terminations.motion_end``).

Step order: after a reset the robot is in the state of frame ``s``, and the command update at the end of the step moves
the target to ``s + 1``. The next physics step therefore drives the robot towards frame ``s + 1``, and the rewards
compare the robot after that step with frame ``s + 1``.

Body tracking uses BeyondMimic's *relative* reference: the reference bodies re-expressed about the robot's anchor body,
with the anchor xy and heading taken from the robot and its height from the reference. Errors in where the robot is
on the floor therefore do not dominate the body rewards; the global anchor terms track those separately.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import numpy as np
import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class MotionLoader:
    """A tracking reference, with joints in the robot's joint order and only the tracked bodies, in their order."""

    def __init__(self, motion_file: str, joint_names: list[str], body_names: list[str], device: str):
        data = np.load(motion_file)
        file_joints, file_bodies = list(data["joint_names"]), list(data["body_names"])
        missing = [n for n in [*joint_names, *body_names] if n not in file_joints and n not in file_bodies]
        if missing:
            raise ValueError(f"{missing} not in the motion file {motion_file}")
        joint_ids = [file_joints.index(n) for n in joint_names]
        body_ids = [file_bodies.index(n) for n in body_names]

        def load(key, ids):
            return torch.tensor(data[key][:, ids], dtype=torch.float32, device=device)

        self.fps = float(data["fps"])
        self.joint_pos = load("joint_pos", joint_ids)
        self.joint_vel = load("joint_vel", joint_ids)
        self.body_pos_w = load("body_pos_w", body_ids)
        self.body_quat_w = load("body_quat_w", body_ids)
        self.body_lin_vel_w = load("body_lin_vel_w", body_ids)
        self.body_ang_vel_w = load("body_ang_vel_w", body_ids)
        self.num_frames = self.joint_pos.shape[0]
        self.foot_names = list(data["foot_names"]) if "foot_names" in data else []
        self.foot_contact = (
            torch.tensor(data["foot_contact"], dtype=torch.bool, device=device) if self.foot_names else None
        )
        """Reference foot contact per frame ``(T, num_feet)``, in ``foot_names`` order (from the sole height)."""


class MotionCommand(CommandTerm):
    cfg: MotionCommandCfg

    def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.body_names = list(cfg.body_names)
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(self.body_names, preserve_order=True)[0], dtype=torch.long, device=self.device
        )
        self.anchor_index = self.body_names.index(cfg.anchor_body_name)
        self.robot_anchor_index = self.robot.body_names.index(cfg.anchor_body_name)
        self.joint_ids, names = self.robot.find_joints(cfg.joint_names, preserve_order=True)
        if names != list(cfg.joint_names):
            raise ValueError(f"Motion command joints {cfg.joint_names} resolve to {names}")

        self.motion = MotionLoader(cfg.motion_file, self.robot.joint_names, self.body_names, self.device)
        if abs(self.motion.fps * env.step_dt - 1.0) > 1e-3:
            raise ValueError(f"Motion file is at {self.motion.fps} Hz, the control rate is {1.0 / env.step_dt} Hz")
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        for name in ("anchor_pos", "anchor_ori", "body_pos", "body_ori", "body_lin_vel", "body_ang_vel", "joint_pos"):
            self.metrics[f"error_{name}"] = torch.zeros(self.num_envs, device=self.device)

    def body_ids(self, names: Sequence[str] | None) -> list[int] | slice:
        """Indices of ``names`` among the tracked bodies (all of them for ``None``)."""
        return slice(None) if names is None else [self.body_names.index(n) for n in names]

    """
    Reference (at the current frame of each env, world frame incl. the env origin).
    """

    @property
    def command(self) -> torch.Tensor:
        """Reference joint positions and velocities of the actioned joints, ``(num_envs, 2 * num_joints)``."""
        return torch.cat((self.joint_pos[:, self.joint_ids], self.joint_vel[:, self.joint_ids]), dim=-1)

    @property
    def joint_pos(self) -> torch.Tensor:
        return self.motion.joint_pos[self.time_steps]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self.motion.joint_vel[self.time_steps]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self.motion.body_pos_w[self.time_steps] + self._env.scene.env_origins[:, None, :]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[self.time_steps]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self.motion.body_lin_vel_w[self.time_steps]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self.motion.body_ang_vel_w[self.time_steps]

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self.body_pos_w[:, self.anchor_index]

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self.body_quat_w[:, self.anchor_index]

    @property
    def body_pos_relative_w(self) -> torch.Tensor:
        """Reference bodies about the robot anchor (robot xy and heading, reference height)."""
        delta_pos, delta_quat = self._relative_transform()
        rel = self.body_pos_w - self.anchor_pos_w[:, None]
        return delta_pos[:, None] + math_utils.quat_apply(delta_quat[:, None].expand(-1, rel.shape[1], -1), rel)

    @property
    def body_quat_relative_w(self) -> torch.Tensor:
        _, delta_quat = self._relative_transform()
        return math_utils.quat_mul(delta_quat[:, None].expand(-1, len(self.body_names), -1), self.body_quat_w)

    def _relative_transform(self) -> tuple[torch.Tensor, torch.Tensor]:
        delta_pos = self.robot_anchor_pos_w.clone()
        delta_pos[:, 2] = self.anchor_pos_w[:, 2]
        delta_quat = math_utils.yaw_quat(
            math_utils.quat_mul(self.robot_anchor_quat_w, math_utils.quat_inv(self.anchor_quat_w))
        )
        return delta_pos, delta_quat

    """
    Robot (tracked bodies, world frame).
    """

    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self.robot.data.joint_pos

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.body_indexes]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w[:, self.body_indexes]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_lin_vel_w[:, self.body_indexes]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_ang_vel_w[:, self.body_indexes]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.robot_anchor_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w[:, self.robot_anchor_index]

    """
    Implementation.
    """

    def _update_metrics(self):
        self.metrics["error_anchor_pos"] = torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_ori"] = math_utils.quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(-1)
        self.metrics["error_body_ori"] = math_utils.quat_error_magnitude(
            self.body_quat_relative_w, self.robot_body_quat_w
        ).mean(-1)
        self.metrics["error_body_lin_vel"] = torch.norm(self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1).mean(-1)
        self.metrics["error_body_ang_vel"] = torch.norm(self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1).mean(-1)
        self.metrics["error_joint_pos"] = torch.norm(
            self.joint_pos[:, self.joint_ids] - self.robot_joint_pos[:, self.joint_ids], dim=-1
        )

    def _resample_command(self, env_ids: Sequence[int]):
        """Reference state initialization: start each env at a random frame (frame 0 if not ``random_start``)."""
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if len(env_ids) == 0:
            return
        if self.cfg.random_start:
            self.time_steps[env_ids] = torch.randint(0, self.motion.num_frames - 1, (len(env_ids),), device=self.device)
        else:
            self.time_steps[env_ids] = 0

        # Root (pelvis) state of the reference, perturbed.
        root_id = self.body_names.index(self.cfg.root_body_name)
        ranges = torch.tensor(
            [self.cfg.pose_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")],
            device=self.device,
        )
        noise = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_pos = self.body_pos_w[env_ids, root_id] + noise[:, :3]
        root_quat = math_utils.quat_mul(
            math_utils.quat_from_euler_xyz(noise[:, 3], noise[:, 4], noise[:, 5]), self.body_quat_w[env_ids, root_id]
        )
        ranges = torch.tensor(
            [self.cfg.velocity_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")],
            device=self.device,
        )
        noise = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_vel = torch.cat(
            (self.body_lin_vel_w[env_ids, root_id], self.body_ang_vel_w[env_ids, root_id]), dim=-1
        ) + noise
        self.robot.write_root_pose_to_sim(torch.cat((root_pos, root_quat), dim=-1), env_ids=env_ids)
        self.robot.write_root_velocity_to_sim(root_vel, env_ids=env_ids)

        # Joint state of the reference; only the actioned joints are perturbed (the others are locked at 0).
        joint_pos = self.joint_pos[env_ids].clone()
        joint_vel = self.joint_vel[env_ids].clone()
        joint_pos[:, self.joint_ids] += math_utils.sample_uniform(
            *self.cfg.joint_position_range, (len(env_ids), len(self.joint_ids)), device=self.device
        )
        limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos = torch.clip(joint_pos, limits[..., 0], limits[..., 1])
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

    def _update_command(self):
        self.time_steps.add_(1).clamp_(max=self.motion.num_frames - 1)

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "_reference_visualizer"):
                self._reference_visualizer = VisualizationMarkers(self.cfg.reference_visualizer_cfg)
            self._reference_visualizer.set_visibility(True)
        elif hasattr(self, "_reference_visualizer"):
            self._reference_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        self._reference_visualizer.visualize(translations=self.body_pos_relative_w.reshape(-1, 3))


@configclass
class MotionCommandCfg(CommandTermCfg):
    """Configuration of :class:`MotionCommand`."""

    class_type: type = MotionCommand

    asset_name: str = MISSING

    motion_file: str = MISSING
    """Tracking reference ``.npz`` (``scripts/tools/h2_csv_to_npz.py``), at the control rate."""

    joint_names: list[str] = MISSING
    """Actioned joints, in command order. All robot joints are written at reset; the others keep their reference."""

    body_names: list[str] = MISSING
    """Tracked bodies."""

    anchor_body_name: str = MISSING
    """Tracked body that anchors the relative reference (must be in ``body_names``)."""

    root_body_name: str = "pelvis"
    """Articulation root body (must be in ``body_names``), whose reference state is written at reset."""

    random_start: bool = True
    """Start each episode at a uniformly random frame; otherwise at frame 0."""

    pose_range: dict[str, tuple[float, float]] = {}
    """Root pose perturbation at reset (x, y, z [m], roll, pitch, yaw [rad])."""

    velocity_range: dict[str, tuple[float, float]] = {}
    """Root velocity perturbation at reset (x, y, z [m/s], roll, pitch, yaw [rad/s])."""

    joint_position_range: tuple[float, float] = (0.0, 0.0)
    """Actioned joint position perturbation at reset [rad]."""

    reference_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/motion_reference",
        markers={
            "sphere": sim_utils.SphereCfg(
                radius=0.04, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.6, 1.0))
            )
        },
    )

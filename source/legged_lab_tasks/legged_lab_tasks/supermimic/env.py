# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""The ``h2_track`` environment as the SuperMimic simulator: logged states, terminal states and the sim context.

:class:`TrackingEnv` keeps, for the envs that ``step`` resets, their robot state from before the reset, so every logged
transition ends in the state the physics reached. :meth:`TrackingEnv.sim_context` is the per-env context ``xi`` the
world model is conditioned on: the domain randomization of ``h2_track`` (foot friction, torso center-of-mass offset,
and the per-joint stiffness / damping scales, which include the motor strength).
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv

from .mdp import flatten_state
from .rotations import quat_to_mat


class TrackingEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, command_name: str = "motion", **kwargs):
        self._in_step = False
        self.terminal_ids, self.terminal_state = None, None
        super().__init__(cfg, **kwargs)
        command = self.command_manager.get_term(command_name)
        self.command, self.robot = command, command.robot
        self.joint_ids = command.joint_ids
        self._static_context = self._startup_context()

    def robot_state(self) -> torch.Tensor:
        """Flat state ``(p, quat, v, w, q, qd)`` of the root link (position in the env frame) and actioned joints."""
        d = self.robot.data
        p = d.root_link_pos_w - self.scene.env_origins
        R = quat_to_mat(d.root_link_quat_w)
        # link velocity from the CoM velocity as ArticulationData.root_link_vel_w does: after a reset writes the
        # root velocity, root_com_vel_w is current but the cached root_link_vel_w is not until the next sim step
        vel = d.root_com_vel_w.clone()
        vel[:, :3] += torch.linalg.cross(vel[:, 3:], (R @ -d.body_com_pos_b[:, 0, :, None]).squeeze(-1), dim=-1)
        S = (p, R, vel[:, :3], vel[:, 3:], d.joint_pos[:, self.joint_ids], d.joint_vel[:, self.joint_ids])
        return flatten_state(S)

    def sim_context(self) -> torch.Tensor:
        """``xi = [foot static / dynamic friction (2 per foot), torso CoM offset (3), Kp scale (J), Kd scale (J)]``."""
        d, j = self.robot.data, self.joint_ids
        kp = d.joint_stiffness[:, j] / d.default_joint_stiffness[:, j]
        kd = d.joint_damping[:, j] / d.default_joint_damping[:, j]
        return torch.cat((self._static_context, kp, kd), -1)

    def _startup_context(self) -> torch.Tensor:
        """The startup randomization: friction of the foot shapes and torso CoM offset (from the mean over envs)."""
        view = self.robot.root_physx_view
        shapes = [self.robot._physics_sim_view.create_rigid_body_view(p).max_shapes for p in view.link_paths[0]]
        materials = view.get_material_properties()  # (N, shapes, [static, dynamic, restitution])
        feet = self.cfg.rewards.feet_contact_match.params["foot_body_names"]
        friction = []
        for name in feet:
            b = self.robot.body_names.index(name)
            start = sum(shapes[:b])
            friction.append(materials[:, start : start + shapes[b], :2].mean(1))
        torso = self.robot.find_bodies(self.cfg.events.torso_com.params["asset_cfg"].body_names)[0][0]
        com = view.get_coms()[:, torso, :3]
        return torch.cat((*friction, com - com.mean(0)), -1).to(self.device)

    def _reset_idx(self, env_ids):
        if self._in_step and len(env_ids):
            self.terminal_ids, self.terminal_state = env_ids.clone(), self.robot_state()[env_ids]
        super()._reset_idx(env_ids)

    def step(self, action):
        self.terminal_ids, self.terminal_state = None, None
        self._in_step = True
        try:
            return super().step(action)
        finally:
            self._in_step = False

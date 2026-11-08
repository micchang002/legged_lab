# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Analytic observation, reward, termination and critic heads of the H2 tracking task (``h2_track``) for SuperMimic.

State tuple ``S = (p, R, v, w, q, qd)``: root (pelvis) link position in the env frame, rotation matrix, world linear
and angular velocity of the root link, and positions / velocities of the actioned joints (the other joints are locked
at 0). The heads reproduce the environment's terms on a state, so they apply to logged simulator states and to
world-model predictions alike; the weights, kernel widths and thresholds are read from the environment config.

Timing follows ``h2_track``: at an observation the command shows frame ``f``; the step's reward and termination
compare the state after the step with frame ``f``, and the next observation shows ``f + 1``.

Not modeled (they need contact forces): ``feet_contact_match``, ``undesired_contacts``, ``feet_slide`` and the
``base_contact`` termination.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.sim.utils import get_current_stage

from ..tasks.manager_based.locomotion.h2_him.mdp import observations as him_obs
from .kinematics import Kinematics
from .rotations import mat_to_6d, mat_to_quat, quat_to_mat, rot_angle_sq, yaw_mat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

TRACKING_TERMS = (
    "motion_global_anchor_pos",
    "motion_global_anchor_ori",
    "motion_body_pos",
    "motion_body_ori",
    "motion_body_lin_vel",
    "motion_body_ang_vel",
    "motion_joint_pos",
)
"""The environment's tracking kernels, in the order :meth:`TrackingMDP.reward` evaluates them."""


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor):
    j = (x.shape[-1] - 13) // 2
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13 : 13 + j], x[..., 13 + j :]


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(H.transpose(-1, -2) @ R),
            (Rt @ v.unsqueeze(-1)).squeeze(-1),
            (Rt @ w.unsqueeze(-1)).squeeze(-1),
            q,
            qd,
        ),
        -1,
    )


class TrackingMDP:
    """The heads of the motion command ``command_name`` of a live ``h2_track`` environment."""

    def __init__(self, env: ManagerBasedRLEnv, command_name: str = "motion"):
        cfg, command = env.cfg, env.command_manager.get_term(command_name)
        robot, motion = command.robot, command.motion
        self.device, self.dt = env.device, env.step_dt
        self.num_joints, self.num_frames = len(command.joint_ids), motion.num_frames
        self.state_dim, self.inv_dim = 13 + 2 * self.num_joints, 13 + 2 * self.num_joints
        self.obs_dim = 6 + 3 * self.num_joints
        self.goal_dim = 2 * self.num_joints + 6

        # reference, at the tracked bodies and the actioned joints
        self.ref_q, self.ref_qd = motion.joint_pos[:, command.joint_ids], motion.joint_vel[:, command.joint_ids]
        self.ref_p, self.ref_R = motion.body_pos_w, quat_to_mat(motion.body_quat_w)
        self.ref_v, self.ref_w = motion.body_lin_vel_w, motion.body_ang_vel_w
        self.anchor = command.anchor_index
        self.ee = command.body_ids(cfg.terminations.ee_body_pos.params["body_names"])

        # robot
        self.body_ids = command.body_indexes.tolist()
        self.anchor_body_id = self.body_ids[self.anchor]
        self.default_q = robot.data.default_joint_pos[0, command.joint_ids].clone()
        limits = robot.data.soft_joint_pos_limits[0, command.joint_ids]
        self.soft_lo, self.soft_hi = limits[:, 0].clone(), limits[:, 1].clone()
        # actioned joints -> all joints (the locked ones stay 0), as a matmul so that it is differentiable
        self.to_all_joints = torch.zeros(self.num_joints, robot.num_joints, device=self.device)
        self.to_all_joints[torch.arange(self.num_joints), torch.as_tensor(command.joint_ids)] = 1.0
        prim_path = robot.cfg.prim_path.replace(env.scene.env_regex_ns, env.scene.env_prim_paths[0])
        com = robot.root_physx_view.get_coms()[..., :3].mean(0)
        self.kin = Kinematics(get_current_stage(), prim_path, robot.body_names, robot.joint_names, com, self.device)
        # the randomized torso CoM offset in the sim context (layout of TrackingEnv.sim_context)
        num_feet = len(cfg.rewards.feet_contact_match.params["foot_body_names"])
        self.xi_com = slice(2 * num_feet, 2 * num_feet + 3)
        self.com_body_id = robot.find_bodies(cfg.events.torso_com.params["asset_cfg"].body_names)[0][0]

        # reward / termination / observation-noise settings of the environment
        r, t = cfg.rewards, cfg.terminations
        self.tracking = [(getattr(r, n).weight, getattr(r, n).params["std"]) for n in TRACKING_TERMS]
        self.w_action_rate, self.w_joint_limit = r.action_rate_l2.weight, r.joint_limit.weight
        self.w_termination = r.termination_penalty.weight
        self.max_step_reward = sum(w for w, _ in self.tracking) * self.dt
        self.th_anchor_z = t.anchor_pos.params["threshold"]
        self.th_anchor_ori = t.anchor_ori.params["threshold"]
        self.th_ee_z = t.ee_body_pos.params["threshold"]
        j = self.num_joints
        self.obs_noise = torch.tensor(
            [him_obs._NOISE_ANG_VEL] * 3 + [him_obs._NOISE_GRAVITY] * 3 + [him_obs._NOISE_JOINT_POS] * j
            + [him_obs._NOISE_JOINT_VEL] * j + [him_obs._NOISE_LAST_ACTION] * j,
            device=self.device,
        )  # fmt: skip
        self.goal_noise = torch.zeros(self.goal_dim, device=self.device)
        self.goal_noise[2 * j :] = cfg.observations.motion.anchor_ori_b.noise.n_max

    # ---------------- kinematics ----------------
    def bodies(self, S, body_ids: list[int] | None = None, xi: torch.Tensor | None = None):
        """Tracked-body (or ``body_ids``) world positions, rotations, COM linear and angular velocities.

        The COM velocities use the randomized torso CoM of the sim context ``xi`` if given, else the mean CoM.
        """
        p, R, v, w, q, qd = S
        ids = self.body_ids if body_ids is None else body_ids
        com = None
        if xi is not None:
            com = self.kin.com.expand(xi.shape[:-1] + self.kin.com.shape).clone()
            com[..., self.com_body_id, :] += xi[..., self.xi_com]
        return self.kin.forward(p, R, v, w, q @ self.to_all_joints, qd @ self.to_all_joints, ids, com)

    def _relative_reference(self, P, R, f):
        """Reference bodies about the robot anchor: robot anchor xy and heading, reference anchor height."""
        a, rp, rR = self.anchor, self.ref_p[f], self.ref_R[f]
        dR = yaw_mat(R[..., a, :, :] @ rR[..., a, :, :].transpose(-1, -2))
        anchor = torch.cat((P[..., a, :2], rp[..., a, 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + (dR.unsqueeze(-3) @ (rp - rp[..., a : a + 1, :]).unsqueeze(-1)).squeeze(-1)
        return ref_bp, dR.unsqueeze(-3) @ rR

    # ---------------- observation ----------------
    def obs(self, S, a_prev) -> torch.Tensor:
        """Noise-free one-step proprioception (``proprio_one_step_obs``)."""
        p, R, v, w, q, qd = S
        w_b = (R.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)
        return torch.cat((w_b, -R[..., 2, :], q - self.default_q, qd, a_prev), -1)

    def goal(self, S, f) -> torch.Tensor:
        """Noise-free reference command (``motion`` group): reference joint state and anchor orientation."""
        R_anchor = self.bodies(S, [self.anchor_body_id])[1][..., 0, :, :]
        rel = mat_to_6d(R_anchor.transpose(-1, -2) @ self.ref_R[f, self.anchor])
        return torch.cat((self.ref_q[f], self.ref_qd[f], rel), -1)

    def add_obs_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    def add_goal_noise(self, g: torch.Tensor) -> torch.Tensor:
        return g + (2 * torch.rand_like(g) - 1) * self.goal_noise

    # ---------------- reward / termination ----------------
    def reward(self, S, f, a, a_prev, xi=None, bodies=None, terms: bool = False):
        """Step reward (multiplied by dt) of reaching ``S`` at frame ``f``, without the termination penalty."""
        P, R, V, W = self.bodies(S, xi=xi) if bodies is None else bodies
        q = S[4]
        A = self.anchor
        rp, rR = self.ref_p[f], self.ref_R[f]
        ref_bp, ref_bR = self._relative_reference(P, R, f)
        errors = (
            ((rp[..., A, :] - P[..., A, :]) ** 2).sum(-1),
            rot_angle_sq(rR[..., A, :, :], R[..., A, :, :]),
            ((ref_bp - P) ** 2).sum(-1).mean(-1),
            rot_angle_sq(ref_bR, R).mean(-1),
            ((self.ref_v[f] - V) ** 2).sum(-1).mean(-1),
            ((self.ref_w[f] - W) ** 2).sum(-1).mean(-1),
            ((self.ref_q[f] - q) ** 2).mean(-1),
        )
        kernels = [torch.exp(-e / std**2) for e, (_, std) in zip(errors, self.tracking)]
        action_rate = ((a - a_prev) ** 2).sum(-1)
        joint_limit = (torch.relu(self.soft_lo - q) + torch.relu(q - self.soft_hi)).sum(-1)
        r = sum(w * k for k, (w, _) in zip(kernels, self.tracking))
        r = (r + self.w_action_rate * action_rate + self.w_joint_limit * joint_limit) * self.dt
        if terms:
            return r, {**dict(zip(TRACKING_TERMS, kernels)), "action_rate_l2": action_rate, "joint_limit": joint_limit}
        return r

    def _termination_errors(self, P, R, f):
        A, rp, rR = self.anchor, self.ref_p[f], self.ref_R[f]
        e_z = (rp[..., A, 2] - P[..., A, 2]).abs()
        e_ori = (rR[..., A, 2, 2] - R[..., A, 2, 2]).abs()  # z of the anchor's projected gravity
        e_ee = (rp[..., self.ee, 2] - P[..., self.ee, 2]).abs()  # the relative reference keeps the height
        return e_z, e_ori, e_ee

    def termination(self, S, f, bodies=None) -> torch.Tensor:
        P, R, _, _ = self.bodies(S) if bodies is None else bodies
        e_z, e_ori, e_ee = self._termination_errors(P, R, f)
        return (e_z > self.th_anchor_z) | (e_ori > self.th_anchor_ori) | (e_ee > self.th_ee_z).any(-1)

    def soft_termination(self, S, f, bodies=None, tz: float = 0.02, tt: float = 0.04) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts (sigmoid-softened thresholds)."""
        P, R, _, _ = self.bodies(S) if bodies is None else bodies
        e_z, e_ori, e_ee = self._termination_errors(P, R, f)
        alive = (1 - torch.sigmoid((e_z - self.th_anchor_z) / tz)) * (1 - torch.sigmoid((e_ori - self.th_anchor_ori) / tt))
        alive = alive * (1 - torch.sigmoid((e_ee - self.th_ee_z) / tz)).prod(-1)
        return 1 - alive

    # ---------------- critic ----------------
    def critic_features(self, S, f, xi, bodies=None) -> torch.Tensor:
        """Invariant state, reference command, robot-vs-reference errors, clip phase and sim context."""
        P, R, _, _ = self.bodies(S) if bodies is None else bodies
        A, q = self.anchor, S[4]
        Ht = yaw_mat(S[1]).transpose(-1, -2)
        ref_bp, _ = self._relative_reference(P, R, f)
        e_body = (Ht.unsqueeze(-3) @ (ref_bp - P).unsqueeze(-1)).squeeze(-1).flatten(-2)
        e_anchor = (Ht @ (self.ref_p[f, A] - P[..., A, :]).unsqueeze(-1)).squeeze(-1)
        rel = mat_to_6d(R[..., A, :, :].transpose(-1, -2) @ self.ref_R[f, A])
        phase = (f.float() / (self.num_frames - 1)).unsqueeze(-1)
        cmd = (self.ref_q[f], self.ref_qd[f])
        return torch.cat((invariant_features(S), self.ref_q[f] - q, *cmd, e_body, e_anchor, rel, phase, xi), -1)

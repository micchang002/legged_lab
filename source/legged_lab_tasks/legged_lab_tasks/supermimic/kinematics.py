# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Differentiable forward kinematics of an articulation in torch, built from its USD joints.

The SuperMimic reward, observation and termination heads need the tracked-body poses and velocities of imagined
states, so the same FK serves logged simulator states and world-model predictions (supermimic_vibed builds it from the
MJCF instead). Each USD joint relates its two bodies through a joint frame on each, ``body0 * T0 * R_axis(q) =
body1 * T1``, which gives the child pose from the parent pose and the joint position.
"""

from __future__ import annotations

import torch
from pxr import Usd, UsdPhysics

from .rotations import axis_angle_to_mat, quat_to_mat

_AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}


class Kinematics:
    """Link poses and velocities from the root link state and the joint state, in the articulation's body and joint
    order (Isaac Lab ``body_names`` / ``joint_names``).

    Args:
        stage: The USD stage.
        robot_prim_path: Prim path of one robot instance (e.g. ``/World/envs/env_0/Robot``).
        body_names: The articulation's bodies; the first one is the root.
        joint_names: The articulation's joints (the order of ``q``).
        body_com: Center of mass of each body in its link frame ``(num_bodies, 3)``, for the COM velocities.
        device: Torch device.
    """

    def __init__(self, stage, robot_prim_path: str, body_names: list[str], joint_names: list[str],
                 body_com: torch.Tensor, device: str):
        n = len(body_names)
        self.parent, self.joint = [-1] * n, [-1] * n
        axis = torch.zeros(n, 3)
        p0, q0, p1, q1 = torch.zeros(n, 3), torch.zeros(n, 4), torch.zeros(n, 3), torch.zeros(n, 4)
        q0[:, 0] = q1[:, 0] = 1.0
        for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_prim_path)):
            if not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim)
            body0, body1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if not body0 or not body1 or joint.GetExcludeFromArticulationAttr().Get():
                continue  # the root's joint to the world, or a loop-closing joint
            parent, child = body_names.index(body0[0].name), body_names.index(body1[0].name)
            if prim.IsA(UsdPhysics.RevoluteJoint):
                self.joint[child] = joint_names.index(prim.GetName())
                axis[child] = torch.tensor(_AXES[UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()])
            elif not prim.IsA(UsdPhysics.FixedJoint):
                raise ValueError(f"Unsupported joint type {prim.GetTypeName()} at {prim.GetPath()}")
            self.parent[child] = parent
            for pos, quat, attr_pos, attr_rot in (
                (p0, q0, joint.GetLocalPos0Attr(), joint.GetLocalRot0Attr()),
                (p1, q1, joint.GetLocalPos1Attr(), joint.GetLocalRot1Attr()),
            ):
                pos[child] = torch.tensor(list(attr_pos.Get()))
                rot = attr_rot.Get()
                quat[child] = torch.tensor([rot.GetReal(), *rot.GetImaginary()])
        roots = [i for i in range(n) if self.parent[i] < 0]
        if roots != [0]:
            raise ValueError(f"Expected the first body to be the only root, got {[body_names[i] for i in roots]}")
        # parents before children
        self.order, frontier = [], [0]
        while frontier:
            self.order += frontier
            frontier = [c for c in range(n) if self.parent[c] in frontier]
        self.body_names, self.device = body_names, device
        self.p0, self.R0, self.axis = p0.to(device), quat_to_mat(q0).to(device), axis.to(device)
        self.R1t = quat_to_mat(q1).transpose(-1, -2).to(device)
        self.p1 = p1.to(device)
        self.com = body_com.to(device)

    def closure(self, body_ids: list[int]) -> list[int]:
        """``body_ids`` and all their ancestors, parents before children."""
        needed = set()
        for b in body_ids:
            while b >= 0 and b not in needed:
                needed.add(b)
                b = self.parent[b]
        return [b for b in self.order if b in needed]

    def forward(self, p, R, v, w, q, qd, body_ids: list[int], com: torch.Tensor | None = None):
        """World positions, rotations, COM linear velocities and angular velocities of ``body_ids``.

        Args:
            p, R, v, w: root link position (..., 3), rotation (..., 3, 3), world linear / angular velocity (..., 3).
            q, qd: joint positions / velocities (..., num_joints), in ``joint_names`` order.
            body_ids: Indices into ``body_names``.
            com: Centers of mass in the link frames (..., num_bodies, 3), if not the constructor's ``body_com``.
        """
        com = self.com if com is None else com
        P, Rs, V, W = {0: p}, {0: R}, {0: v}, {0: w}
        for i in self.closure(body_ids)[1:]:
            par = self.parent[i]
            pj = P[par] + (Rs[par] @ self.p0[i, :, None]).squeeze(-1)  # joint anchor
            Rj = Rs[par] @ self.R0[i]  # joint frame at q = 0
            j = self.joint[i]
            if j >= 0:
                Rjq = Rj @ axis_angle_to_mat(self.axis[i], q[..., j])
                w_rel = (Rj @ self.axis[i, :, None]).squeeze(-1) * qd[..., j : j + 1]
            else:
                Rjq, w_rel = Rj, torch.zeros_like(pj)
            Rs[i] = Rjq @ self.R1t[i]
            P[i] = pj - (Rs[i] @ self.p1[i, :, None]).squeeze(-1)
            W[i] = W[par] + w_rel
            V[i] = V[par] + torch.cross(W[par], P[i] - P[par], dim=-1) + torch.cross(w_rel, P[i] - pj, dim=-1)
        com_arm = [(Rs[b] @ com[..., b, :, None]).squeeze(-1) for b in body_ids]
        return (
            torch.stack([P[b] for b in body_ids], -2),
            torch.stack([Rs[b] for b in body_ids], -3),
            torch.stack([V[b] + torch.cross(W[b], c, dim=-1) for b, c in zip(body_ids, com_arm)], -2),
            torch.stack([W[b] for b in body_ids], -2),
        )

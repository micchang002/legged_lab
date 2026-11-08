# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""SuperMimic on the A1 parkour task (``a1_parkour``): the simulator and the analytic heads.

The state, terrain, height scan, contact model, world model and HIM policy are those of :mod:`.locomotion`
(``h2_him``). This module changes what differs on the A1:

- Sim context: the A1 has explicit PD actuators, whose randomized gains Isaac Lab keeps in the actuator models (the
  simulator's joint gains are zero), so the Kp and Kd scales are read from them. The startup mass randomization (trunk
  + U(0, 3) kg, the leg links x U(0.8, 1.2)) is added as the mass scale of each body.
- Action latency: the first 0 or 1 physics steps of a step keep the previous joint targets, so the training script
  gives the world model the previous action as part of its context.
- Rewards (:data:`A1_MODELED_REWARDS`): WMP ``a1_amp``'s terms. ``torques_l2`` is the PD torque at the state after the
  step, clipped at the effort limits and scaled by the mean square motor strength; ``feet_air_time`` is Isaac Lab's
  quadruped term, the air time of each foot that touches down in the step (the increase of its soft contact over the
  step) minus the threshold; ``action_smoothness`` needs the action before the previous one. ``dof_acc_l2`` is the
  finite difference over the step, far below the environment's last-physics-step acceleration.
- Terminations: ``base_contact`` (a bottom corner of the trunk collision box less than ``TRUNK_CONTACT_CLEARANCE``
  above the terrain) and ``fallen``.
- AMP features (:meth:`A1VelocityMDP.amp_features`): the AMP state of :class:`~legged_lab_tasks.amp.AMPEnv` computed
  from a state, in the joint order of the reference clips (``cfg.amp_motion_joints``), so that the style reward is
  differentiable through imagined rollouts.
- World model (:class:`A1WorldModel`): :class:`LocomotionWorldModel` with a head that predicts the environment's
  ``base_contact`` termination of a step.

``scripts/supermimic/check_a1_him_mdp.py`` measures the heads and the contact heights against the environment.
"""

from __future__ import annotations

import torch

from isaaclab.sim.utils import get_current_stage

from ..mdp import terrain_height_map
from ..mdp.observations import _NOISE_SCALES
from .kinematics import Kinematics
from .locomotion import LocomotionEnv, LocomotionWorldModel, VelocityMDP
from .networks import mlp, run_mlp

FOOT_CONTACT_HEIGHT = 0.025
"""Foot link origin (the centre of the 2 cm foot sphere) height above the terrain (m) below which the foot is in
contact; the best agreement with the contact sensor under random actions (``check_a1_him_mdp.py``)."""

CONTACT_SOFTNESS = 0.005
"""Width (m) of the sigmoid of the foot and trunk contact heights (``h2_him``: 0.01)."""

TRUNK_BOTTOM_CORNERS = [[x, y, -0.057] for x in (-0.215, 0.275) for y in (-0.08, 0.08)]
"""Bottom corners of the trunk collision box in the trunk link frame (m): the A1 USD's 0.49 x 0.16 x 0.114 m box,
centred 0.03 m ahead of the link origin. A pitched or rolled trunk touches the ground with them while its origin is
still 0.16-0.22 m up."""

TRUNK_CONTACT_CLEARANCE = 0.01
"""Height of a trunk bottom corner above the terrain (m) below which the trunk is in contact (``base_contact``); it
catches 97 % of the environment's trunk contacts on policy rollouts (``check_a1_him_mdp.py``)."""

SCAN_NOISE = 0.1
"""Uniform noise of the policy's height scan (m), as ``h2_him``."""

A1_MODELED_REWARDS = (
    "track_lin_vel_xy_exp",
    "track_ang_vel_z_exp",
    "stuck",
    "lin_vel_z_l2",
    "torques_l2",
    "action_rate_l2",
    "action_smoothness",
    "dof_error_l2",
    "dof_acc_l2",
    "feet_air_time",
)
"""The environment's reward terms the heads reproduce (the task has no termination penalty)."""

A1_TERMINATIONS = ("base_contact", "fallen")
"""The environment's terminations the heads reproduce (``time_out`` is a truncation)."""


class A1LocomotionEnv(LocomotionEnv):
    """The ``a1_parkour`` environment as the SuperMimic simulator; :class:`LocomotionEnv` with the A1 sim context."""

    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, foot_body_names=".*_foot", **kwargs)
        # the actuators' gains before any reset randomization: the nominal gains
        self.kp_nominal = self.actuator_values("stiffness")[0].clone()
        self.kd_nominal = self.actuator_values("damping")[0].clone()
        self.effort_limit = self.actuator_values("effort_limit")[0].clone()

    def actuator_values(self, name: str) -> torch.Tensor:
        """Per-joint ``stiffness``, ``damping`` or ``effort_limit`` of the actuator models, (N, actioned joints)."""
        out = torch.zeros(self.num_envs, self.robot.num_joints, device=self.device)
        for actuator in self.robot.actuators.values():
            out[:, actuator.joint_indices] = getattr(actuator, name)
        return out[:, self.joint_ids]

    def sim_context(self) -> torch.Tensor:
        """``xi = [foot static / dynamic friction (2 per foot), trunk CoM offset (3), body mass scale (bodies), Kp scale
        (J), Kd scale (J)]``."""
        kp = self.actuator_values("stiffness") / self.kp_nominal
        kd = self.actuator_values("damping") / self.kd_nominal
        return torch.cat((self._static_context, kp, kd), -1)

    def _startup_context(self) -> torch.Tensor:
        mass_scale = self.robot.root_physx_view.get_masses() / self.robot.data.default_mass
        return torch.cat((super()._startup_context(), mass_scale.to(self.device)), -1)


class A1WorldModel(LocomotionWorldModel):
    """:class:`LocomotionWorldModel` with a base-contact head: the logit of the environment's ``base_contact``
    termination at the end of a step, from the dynamics' inputs at its start (a separate MLP on the same normalized
    inputs, trained by binary cross-entropy on the logged flags)."""

    def __init__(self, num_joints: int, ctx_dim: int, hidden=(2048, 2048, 2048)):
        super().__init__(num_joints, ctx_dim, hidden)
        self.contact_head = mlp(self.in_dim, [512, 256], 1)

    def contact_logit(self, S, a, ctx) -> torch.Tensor:
        """Logit of a trunk contact in the step from ``S`` with action ``a`` and context ``ctx`` (...)."""
        return run_mlp(self.contact_head, self.in_norm(self.inputs(S, a, ctx))).squeeze(-1)


class A1VelocityMDP(VelocityMDP):
    """The heads of the velocity command ``base_velocity`` of a live :class:`A1LocomotionEnv`.

    Builds its settings from the A1 configuration instead of :class:`VelocityMDP`'s (the ``h2_him`` reward set) and
    keeps its terrain, scan, kinematics, command, observation and critic heads.
    """

    def __init__(self, env: A1LocomotionEnv, heightmap_resolution: float = 0.05):
        cfg, robot = env.cfg, env.robot
        self.device, self.dt = env.device, env.step_dt
        joint_ids = list(env.joint_ids)
        J = self.num_joints = len(joint_ids)
        self.state_dim = 13 + 2 * J
        self.obs_dim = 9 + 3 * J  # one_step_obs

        # robot
        self.default_q = robot.data.default_joint_pos[0, joint_ids].clone()
        self.to_all_joints = torch.zeros(J, robot.num_joints, device=self.device)
        self.to_all_joints[torch.arange(J), torch.as_tensor(joint_ids)] = 1.0
        prim_path = robot.cfg.prim_path.replace(env.scene.env_regex_ns, env.scene.env_prim_paths[0])
        com = robot.root_physx_view.get_coms()[..., :3].mean(0)
        self.kin = Kinematics(get_current_stage(), prim_path, robot.body_names, robot.joint_names, com, self.device)
        # FK bodies: root (for its CoM velocity), feet, trunk
        self.num_feet = len(env.foot_ids)
        trunk = robot.find_bodies(cfg.terminations.base_contact.params["sensor_cfg"].body_names)[0]
        self.fk_ids = [0, *env.foot_ids, *trunk]
        # sim context layout of A1LocomotionEnv.sim_context
        self.xi_com = slice(2 * self.num_feet, 2 * self.num_feet + 3)
        self.xi_kp = slice(-2 * J, -J)
        self.xi_kd = slice(-J, None)
        self.com_body_id = robot.find_bodies(cfg.events.base_com.params["asset_cfg"].body_names)[0][0]
        # PD torque: nominal gains, effort limits, action scale and the mean square motor strength U(lo, hi)
        self.kp, self.kd, self.effort = env.kp_nominal, env.kd_nominal, env.effort_limit
        self.action_scale = cfg.actions.joint_pos.scale
        lo, hi = cfg.scene.robot.actuators["hips"].strength_range
        self.strength_sq = (hi**3 - lo**3) / (3 * (hi - lo))

        # terrain: height map and the height scanner's grid
        self.heights, origin, self.hs = terrain_height_map(env, heightmap_resolution)
        self.map_origin = torch.tensor(origin, device=self.device)
        scanner = cfg.scene.height_scanner
        starts, _ = scanner.pattern_cfg.func(scanner.pattern_cfg, self.device)
        self.scan_points = starts[:, :2] + torch.tensor(scanner.offset.pos[:2], device=self.device)
        self.scan_dim = len(self.scan_points)

        # command
        c = cfg.commands.base_velocity
        assert c.heading_command
        self.heading_stiffness, self.ang_range = c.heading_control_stiffness, c.ranges.ang_vel_z

        # rewards
        r = cfg.rewards
        self.weights = {}
        for name, term in r.to_dict().items():
            if term is None or term["weight"] == 0.0:
                continue
            if name not in A1_MODELED_REWARDS:
                raise ValueError(f"A1VelocityMDP: reward term '{name}' is not modeled.")
            self.weights[name] = term["weight"]
        self.w_termination = 0.0
        self.std_lin = r.track_lin_vel_xy_exp.params["std"]
        self.lin_clip = r.track_lin_vel_xy_exp.params["clip"]
        self.std_ang = r.track_ang_vel_z_exp.params["std"]
        self.stuck_threshold = r.stuck.params["command_threshold"]
        self.air_threshold = r.feet_air_time.params["threshold"]

        # terminations
        t = cfg.terminations
        active = {name for name, term in t.to_dict().items() if term is not None and not term["time_out"]}
        if active != set(A1_TERMINATIONS):
            raise ValueError(f"A1VelocityMDP: terminations {active} differ from the modeled {A1_TERMINATIONS}.")

        self.trunk_corners = torch.tensor(TRUNK_BOTTOM_CORNERS, device=self.device)

        # AMP: actioned joints in the reference clips' order
        names = [robot.joint_names[i] for i in joint_ids]
        self.amp_ids = [names.index(name) for name in cfg.amp_motion_joints]

        # observation noise (one_step_obs) and height-scan noise
        self.obs_noise = torch.tensor(_NOISE_SCALES, device=self.device)
        self.scan_noise = SCAN_NOISE

    def foot_contact(self, bodies) -> torch.Tensor:
        """Soft contact of each foot (..., feet)."""
        P = bodies[0][..., 1 : 1 + self.num_feet, :]
        clearance = P[..., 2] - self.terrain(P[..., :2])
        return torch.sigmoid((FOOT_CONTACT_HEIGHT - clearance) / CONTACT_SOFTNESS)

    def reward(self, S, S1, cmd, a, a_prev, a_prev2, xi, times, bodies, bodies1, terms: bool = False):
        """Step reward (multiplied by dt) of the step from ``S`` to ``S1`` under ``cmd``.

        ``times`` and ``bodies`` are the feet's air / contact times and :meth:`bodies` of ``S``, ``bodies1`` of ``S1``;
        ``a_prev2`` is the action before ``a_prev``.
        """
        p, R, v, w, q, qd = S1
        v_b = self.base_lin_vel(S1, bodies1)
        w_b = (R.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)
        c = cmd[..., :2]
        # WMP: each velocity component clipped to at most lin_clip beyond the command in its direction
        upper = torch.where(c < 0, torch.full_like(c, 1e5), c + self.lin_clip)
        lower = torch.where(c > 0, torch.full_like(c, -1e5), c - self.lin_clip)
        v_xy = torch.minimum(torch.maximum(v_b[..., :2], lower), upper)
        kp, kd = self.kp * xi[..., self.xi_kp], self.kd * xi[..., self.xi_kd]
        tau = kp * (self.default_q + self.action_scale * a - q) - kd * qd
        tau = torch.minimum(torch.maximum(tau, -self.effort), self.effort)
        # the increase of the soft contact: zero for a foot that stays down (its soft contact is below 1)
        touchdown = (self.foot_contact(bodies1) - self.foot_contact(bodies)).clamp(min=0)
        values = {
            "track_lin_vel_xy_exp": torch.exp(-((c - v_xy) ** 2).sum(-1) / self.std_lin**2),
            "track_ang_vel_z_exp": torch.exp(-((cmd[..., 2] - w_b[..., 2]) ** 2) / self.std_ang**2),
            "stuck": ((cmd[..., 0] > self.stuck_threshold) & (v_b[..., 0].abs() < 0.1)).float(),
            "lin_vel_z_l2": v_b[..., 2] ** 2,
            "torques_l2": (tau**2).sum(-1) * self.strength_sq,
            "action_rate_l2": ((a - a_prev) ** 2).sum(-1),
            "action_smoothness": ((a - 2 * a_prev + a_prev2) ** 2).sum(-1),
            "dof_error_l2": ((q - self.default_q) ** 2).sum(-1),
            "dof_acc_l2": (((qd - S[5]) / self.dt) ** 2).sum(-1),  # over the step, not the last physics substep
            "feet_air_time": (touchdown * (times[..., 0] + self.dt - self.air_threshold)).sum(-1) * (c.norm(dim=-1) > 0.1),
        }
        r = sum(w * values[name] for name, w in self.weights.items()) * self.dt
        if terms:
            return r, {name: values[name] for name in self.weights}
        return r

    def amp_features(self, S, bodies) -> torch.Tensor:
        """AMP state ``[joint_pos, root_lin_vel_b, root_ang_vel_b, joint_vel]`` of ``S`` (``motion_observation``)."""
        R, w, q, qd = S[1], S[3], S[4], S[5]
        w_b = (R.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)
        return torch.cat((q[..., self.amp_ids], self.base_lin_vel(S, bodies), w_b, qd[..., self.amp_ids]), -1)

    def trunk_clearance(self, bodies) -> torch.Tensor:
        """Height above the terrain of each bottom corner of the trunk collision box (..., 4)."""
        P, R = bodies[0][..., -1, :], bodies[1][..., -1, :, :]
        corners = P.unsqueeze(-2) + (R.unsqueeze(-3) @ self.trunk_corners.unsqueeze(-1)).squeeze(-1)
        return corners[..., 2] - self.terrain(corners[..., :2])

    def _termination_margins(self, S1, bodies1) -> dict[str, list[tuple[torch.Tensor, float]]]:
        """Per termination, its conditions as ``(margin, softness)``: the condition holds where ``margin > 0``."""
        R, v = S1[1], S1[2]
        clearance = self.trunk_clearance(bodies1)
        return {
            "base_contact": [(TRUNK_CONTACT_CLEARANCE - h, CONTACT_SOFTNESS) for h in clearance.unbind(-1)],
            "fallen": [(-3.0 - v[..., 2], 0.3), (-R[..., 2, 2], 0.05)],  # z velocity below -3 m/s, upside down
        }

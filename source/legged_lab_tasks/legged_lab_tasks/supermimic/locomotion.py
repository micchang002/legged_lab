# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""SuperMimic on the H2 HIM rough-terrain task (``h2_him``): the simulator, the analytic heads, the world model with
terrain context and the HIM policy.

The state tuple is the one of :mod:`.mdp`, ``S = (p, R, v, w, q, qd)``, but the root link position is in the world
frame, where the terrain is looked up. Envs move between terrain levels, so env-frame positions would not locate the
terrain.

Terrain: the height map of :func:`legged_lab_tasks.mdp.terrain_height_map`, read at the nearest cell. The lookups
carry no gradient (heights jump at stair and gap edges); gradients reach terrain-relative heights through the body
heights only. The height scan ``clip(p_z - terrain - SCAN_OFFSET, -1, 1)``, on the height scanner's grid aligned
with the root heading, is the world model's terrain context and the policy's terrain input.

Timing follows the environment: the observation at a state shows the command computed from that state, and the
step's reward compares the state after the step with that command. Imagined rollouts are shorter than the command
resampling interval, so they hold the sampled command; the heading envs' yaw-rate command is recomputed from the
imagined heading each step, as :class:`~isaaclab.envs.mdp.UniformVelocityCommand` does.

Contacts: a foot is in contact when its link origin is less than ``FOOT_CONTACT_HEIGHT`` above the terrain,
softened by a sigmoid of width ``CONTACT_SOFTNESS``. ``feet_air_time`` and ``feet_slide`` use it, with the air and
contact times starting at the contact sensor's and integrated over the rollout. The ``base_contact`` termination is the
torso link origin less than ``TORSO_CONTACT_HEIGHT`` above the terrain. ``scripts/supermimic/check_h2_him_mdp.py``
measures both against the contact sensor.

Not modeled: ``feet_stumble`` (horizontal contact forces), and the ``only_positive_rewards`` clip of the summed reward
(it has no gradient below zero).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sim.utils import get_current_stage
from rsl_rl.modules import HIMEstimator

from ..mdp import terrain_height_map
from ..tasks.manager_based.locomotion.h2_him.mdp import observations as him_obs
from .kinematics import Kinematics
from .mdp import flatten_state, invariant_features
from .networks import RunningNorm, WorldModel, mlp, run_mlp
from .rotations import quat_to_mat, yaw_mat

FOOT_CONTACT_HEIGHT = 0.08
"""Foot link origin height above the terrain (m) below which the foot is in contact."""

TORSO_CONTACT_HEIGHT = 0.3
"""Torso link origin height above the terrain (m) below which the torso is in contact (``base_contact``)."""

CONTACT_SOFTNESS = 0.01
"""Width (m) of the sigmoid of the contact heights."""

SCAN_OFFSET = 0.5
"""Offset of the height scan (m), as Isaac Lab's ``height_scan``."""

MODELED_REWARDS = (
    "track_lin_vel_xy_exp",
    "track_ang_vel_z_exp",
    "ang_vel_xy_l2",
    "dof_acc_l2",
    "action_rate_l2",
    "feet_air_time",
    "flat_orientation_l2",
    "dof_pos_limits",
    "stand_still",
    "feet_slide",
    "joint_deviation_hip",
    "joint_deviation_arms",
    "feet_too_near",
)
"""The environment's reward terms the heads reproduce (``termination_penalty`` is added from the soft termination)."""

UNMODELED_REWARDS = ("feet_stumble",)

TERMINATIONS = ("base_contact", "fallen", "base_tilt")
"""The environment's terminations the heads reproduce (``time_out`` is a truncation)."""


class LocomotionEnv(ManagerBasedRLEnv):
    """The ``h2_him`` environment as the SuperMimic simulator.

    Keeps, for the envs that ``step`` resets, their robot state from before the reset, and gives the per-env sim
    context ``xi``, the velocity command state and the feet's air and contact times.
    """

    def __init__(self, cfg, foot_body_names: str = ".*_ankle_pitch_link", **kwargs):
        self._in_step = False
        self.terminal_ids, self.terminal_state = None, None
        super().__init__(cfg, **kwargs)
        self.robot = self.scene["robot"]
        self.command = self.command_manager.get_term("base_velocity")
        self.joint_ids = self.robot.find_joints(cfg.actions.joint_pos.joint_names)[0]
        self.foot_ids, foot_names = self.robot.find_bodies(foot_body_names)
        self.contact_sensor = self.scene.sensors["contact_forces"]
        self.foot_sensor_ids, sensor_names = self.contact_sensor.find_bodies(foot_body_names)
        assert foot_names == sensor_names
        self._static_context = self._startup_context()

    def robot_state(self) -> torch.Tensor:
        """Flat state ``(p, quat, v, w, q, qd)`` of the root link (world frame) and actioned joints."""
        d = self.robot.data
        R = quat_to_mat(d.root_link_quat_w)
        # link velocity from the CoM velocity, as supermimic.env.TrackingEnv.robot_state
        vel = d.root_com_vel_w.clone()
        vel[:, :3] += torch.linalg.cross(vel[:, 3:], (R @ -d.body_com_pos_b[:, 0, :, None]).squeeze(-1), dim=-1)
        S = (d.root_link_pos_w, R, vel[:, :3], vel[:, 3:], d.joint_pos[:, self.joint_ids], d.joint_vel[:, self.joint_ids])
        return flatten_state(S)

    def sim_context(self) -> torch.Tensor:
        """``xi = [foot static / dynamic friction (2 per foot), torso CoM offset (3), Kp scale (J), Kd scale (J)]``."""
        d, j = self.robot.data, self.joint_ids
        kp = d.joint_stiffness[:, j] / d.default_joint_stiffness[:, j]
        kd = d.joint_damping[:, j] / d.default_joint_damping[:, j]
        return torch.cat((self._static_context, kp, kd), -1)

    def command_state(self):
        """``(command (N, 3) as observed, heading target (N,), heading env (N,))``; standing envs are not heading
        envs."""
        c = self.command
        return c.command.clone(), c.heading_target.clone(), c.is_heading_env & ~c.is_standing_env

    def foot_times(self) -> torch.Tensor:
        """``(N, feet, [air time, contact time])`` of the contact sensor."""
        d = self.contact_sensor.data
        ids = self.foot_sensor_ids
        return torch.stack((d.current_air_time[:, ids], d.current_contact_time[:, ids]), -1)

    def _startup_context(self) -> torch.Tensor:
        """The startup randomization: friction of the foot shapes and torso CoM offset (from the mean over envs)."""
        view = self.robot.root_physx_view
        shapes = [self.robot._physics_sim_view.create_rigid_body_view(p).max_shapes for p in view.link_paths[0]]
        materials = view.get_material_properties()  # (N, shapes, [static, dynamic, restitution])
        friction = []
        for b in self.foot_ids:
            start = sum(shapes[:b])
            friction.append(materials[:, start : start + shapes[b], :2].mean(1))
        torso = self.robot.find_bodies(self.cfg.events.base_com.params["asset_cfg"].body_names)[0][0]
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


class VelocityMDP:
    """The heads of the velocity command ``base_velocity`` of a live :class:`LocomotionEnv`."""

    def __init__(self, env: LocomotionEnv, heightmap_resolution: float = 0.05):
        cfg, robot = env.cfg, env.robot
        self.device, self.dt = env.device, env.step_dt
        joint_ids = list(env.joint_ids)
        J = self.num_joints = len(joint_ids)
        self.state_dim = 13 + 2 * J
        self.obs_dim = 9 + 3 * J  # h2_him one_step_obs

        # robot
        self.default_q = robot.data.default_joint_pos[0, joint_ids].clone()
        limits = robot.data.soft_joint_pos_limits[0, joint_ids]
        self.soft_lo, self.soft_hi = limits[:, 0].clone(), limits[:, 1].clone()
        # actioned joints -> all joints (the locked ones stay 0), as a matmul so that it is differentiable
        self.to_all_joints = torch.zeros(J, robot.num_joints, device=self.device)
        self.to_all_joints[torch.arange(J), torch.as_tensor(joint_ids)] = 1.0
        prim_path = robot.cfg.prim_path.replace(env.scene.env_regex_ns, env.scene.env_prim_paths[0])
        com = robot.root_physx_view.get_coms()[..., :3].mean(0)
        self.kin = Kinematics(get_current_stage(), prim_path, robot.body_names, robot.joint_names, com, self.device)
        # FK bodies: root (for its CoM velocity), feet, torso
        self.num_feet = len(env.foot_ids)
        assert self.num_feet == 2, "feet_air_time is the biped term"
        torso = robot.find_bodies(cfg.terminations.base_contact.params["sensor_cfg"].body_names)[0]
        self.fk_ids = [0, *env.foot_ids, *torso]
        # the randomized torso CoM offset in the sim context (layout of LocomotionEnv.sim_context)
        self.xi_com = slice(2 * self.num_feet, 2 * self.num_feet + 3)
        self.com_body_id = robot.find_bodies(cfg.events.base_com.params["asset_cfg"].body_names)[0][0]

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
            if term is None or term["weight"] == 0.0 or name == "termination_penalty" or name in UNMODELED_REWARDS:
                continue
            if name not in MODELED_REWARDS:
                raise ValueError(f"VelocityMDP: reward term '{name}' is not modeled.")
            self.weights[name] = term["weight"]
        self.w_termination = r.termination_penalty.weight
        self.std_lin = r.track_lin_vel_xy_exp.params["std"]
        self.std_ang = r.track_ang_vel_z_exp.params["std"]
        self.air_threshold = r.feet_air_time.params["threshold"]
        self.stand_threshold = r.stand_still.params["command_threshold"]
        self.near_threshold = r.feet_too_near.params["threshold"]

        def actioned(names):
            ids = robot.find_joints(names)[0]
            return [joint_ids.index(i) for i in ids if i in joint_ids]

        self.limit_ids = actioned(r.dof_pos_limits.params["asset_cfg"].joint_names)
        self.stand_ids = actioned(r.stand_still.params["asset_cfg"].joint_names)
        self.hip_ids = actioned(r.joint_deviation_hip.params["asset_cfg"].joint_names)
        self.arm_ids = actioned(r.joint_deviation_arms.params["asset_cfg"].joint_names)

        # terminations
        t = cfg.terminations
        active = {name for name, term in t.to_dict().items() if term is not None and not term["time_out"]}
        if active != set(TERMINATIONS):
            raise ValueError(f"VelocityMDP: terminations {active} differ from the modeled {TERMINATIONS}.")
        self.max_roll = math.radians(t.base_tilt.params["max_roll_deg"])
        self.max_pitch = math.radians(t.base_tilt.params["max_pitch_deg"])

        # observation noise (h2_him one_step_obs, and its height-scan scale for the scan)
        self.obs_noise = torch.tensor(
            [him_obs._NOISE_ANG_VEL] * 3 + [him_obs._NOISE_GRAVITY] * 3 + [him_obs._NOISE_COMMANDS] * 3
            + [him_obs._NOISE_JOINT_POS] * J + [him_obs._NOISE_JOINT_VEL] * J + [him_obs._NOISE_LAST_ACTION] * J,
            device=self.device,
        )  # fmt: skip
        self.scan_noise = him_obs._NOISE_HEIGHT

    # ---------------- terrain ----------------
    @torch.no_grad()
    def terrain(self, xy: torch.Tensor) -> torch.Tensor:
        """Terrain height at world ``xy`` (..., 2), from the nearest height-map cell (no gradient)."""
        ij = ((xy - self.map_origin) / self.hs).long()
        i = ij[..., 0].clamp(0, self.heights.shape[0] - 1)
        j = ij[..., 1].clamp(0, self.heights.shape[1] - 1)
        return self.heights[i, j]

    def scan(self, S) -> torch.Tensor:
        """Height scan ``clip(p_z - terrain - SCAN_OFFSET, -1, 1)`` on the scanner grid about the root heading."""
        p, R = S[0], S[1]
        H = yaw_mat(R)[..., :2, :2]
        xy = p[..., None, :2] + (H.unsqueeze(-3) @ self.scan_points.unsqueeze(-1)).squeeze(-1)
        return (p[..., 2:3] - self.terrain(xy) - SCAN_OFFSET).clamp(-1.0, 1.0)

    def add_scan_noise(self, h: torch.Tensor) -> torch.Tensor:
        return h + (2 * torch.rand_like(h) - 1) * self.scan_noise

    # ---------------- kinematics ----------------
    def bodies(self, S, xi: torch.Tensor | None = None):
        """World positions, rotations, COM linear and angular velocities of ``[root, feet..., torso]``.

        The COM velocities use the randomized torso CoM of the sim context ``xi`` if given, else the mean CoM.
        """
        p, R, v, w, q, qd = S
        com = None
        if xi is not None:
            com = self.kin.com.expand(xi.shape[:-1] + self.kin.com.shape).clone()
            com[..., self.com_body_id, :] += xi[..., self.xi_com]
        return self.kin.forward(p, R, v, w, q @ self.to_all_joints, qd @ self.to_all_joints, self.fk_ids, com)

    def base_lin_vel(self, S, bodies) -> torch.Tensor:
        """Root CoM linear velocity in the root frame (``base_lin_vel``)."""
        return (S[1].transpose(-1, -2) @ bodies[2][..., 0, :, None]).squeeze(-1)

    def foot_contact(self, bodies) -> torch.Tensor:
        """Soft contact of each foot (..., feet)."""
        P = bodies[0][..., 1 : 1 + self.num_feet, :]
        clearance = P[..., 2] - self.terrain(P[..., :2])
        return torch.sigmoid((FOOT_CONTACT_HEIGHT - clearance) / CONTACT_SOFTNESS)

    def foot_times(self, times: torch.Tensor, bodies) -> torch.Tensor:
        """Air and contact times (..., feet, 2) after a step that ends at ``bodies``."""
        c = self.foot_contact(bodies)
        return torch.stack(((1 - c) * (times[..., 0] + self.dt), c * (times[..., 1] + self.dt)), -1)

    # ---------------- command / observation ----------------
    def command(self, S, cmd, heading, heading_env) -> torch.Tensor:
        """Velocity command at ``S``: ``cmd`` with the heading envs' yaw rate from the heading error."""
        R = S[1]
        err = heading - torch.atan2(R[..., 1, 0], R[..., 0, 0])
        err = torch.atan2(torch.sin(err), torch.cos(err))
        wz = (self.heading_stiffness * err).clamp(*self.ang_range)
        return torch.cat((cmd[..., :2], torch.where(heading_env, wz, cmd[..., 2]).unsqueeze(-1)), -1)

    def obs(self, S, a_prev, cmd) -> torch.Tensor:
        """Noise-free one-step observation (``one_step_obs``)."""
        p, R, v, w, q, qd = S
        w_b = (R.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)
        return torch.cat((w_b, -R[..., 2, :], cmd, q - self.default_q, qd, a_prev), -1)

    def add_obs_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    # ---------------- reward / termination ----------------
    def reward(self, S, S1, cmd, a, a_prev, times1, bodies1, terms: bool = False):
        """Step reward (multiplied by dt) of the step from ``S`` to ``S1`` under ``cmd``, without the termination
        penalty. ``times1`` and ``bodies1`` are :meth:`foot_times` and :meth:`bodies` of ``S1``."""
        p, R, v, w, q, qd = S1
        P, _, V, _ = bodies1
        feet = slice(1, 1 + self.num_feet)
        v_yaw = (yaw_mat(R).transpose(-1, -2) @ V[..., 0, :, None]).squeeze(-1)
        w_b = (R.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)
        speed = cmd[..., :2].norm(dim=-1)
        c = self.foot_contact(bodies1)
        in_mode = c * times1[..., 1] + (1 - c) * times1[..., 0]
        single_stance = c[..., 0] * (1 - c[..., 1]) + c[..., 1] * (1 - c[..., 0])
        dq = (q - self.default_q).abs()
        out_of_limits = torch.relu(self.soft_lo - q) + torch.relu(q - self.soft_hi)
        values = {
            "track_lin_vel_xy_exp": torch.exp(-((cmd[..., :2] - v_yaw[..., :2]) ** 2).sum(-1) / self.std_lin**2),
            "track_ang_vel_z_exp": torch.exp(-((cmd[..., 2] - w[..., 2]) ** 2) / self.std_ang**2),
            "ang_vel_xy_l2": (w_b[..., :2] ** 2).sum(-1),
            "dof_acc_l2": (((qd - S[5]) / self.dt) ** 2).sum(-1),  # over the step, not the last physics substep
            "action_rate_l2": ((a - a_prev) ** 2).sum(-1),
            "feet_air_time": (single_stance * in_mode.min(-1).values).clamp(max=self.air_threshold) * (speed > 0.1),
            "flat_orientation_l2": (R[..., 2, :2] ** 2).sum(-1),
            "dof_pos_limits": out_of_limits[..., self.limit_ids].sum(-1),
            "stand_still": dq[..., self.stand_ids].sum(-1) * (speed < self.stand_threshold),
            "feet_slide": (V[..., feet, :2].norm(dim=-1) * c).sum(-1),
            "joint_deviation_hip": dq[..., self.hip_ids].sum(-1),
            "joint_deviation_arms": dq[..., self.arm_ids].sum(-1),
            "feet_too_near": (self.near_threshold - (P[..., 1, :] - P[..., 2, :]).norm(dim=-1)).clamp(min=0),
        }
        r = sum(w * values[name] for name, w in self.weights.items()) * self.dt
        if terms:
            return r, {name: values[name] for name in self.weights}
        return r

    def _termination_margins(self, S1, bodies1) -> dict[str, list[tuple[torch.Tensor, float]]]:
        """Per termination, its conditions as ``(margin, softness)``: the condition holds where ``margin > 0``."""
        R, v = S1[1], S1[2]
        torso = bodies1[0][..., -1, :]
        roll = torch.atan2(R[..., 2, 1], R[..., 2, 2])
        pitch = torch.asin((-R[..., 2, 0]).clamp(-1.0, 1.0))
        return {
            "base_contact": [(TORSO_CONTACT_HEIGHT - (torso[..., 2] - self.terrain(torso[..., :2])), CONTACT_SOFTNESS)],
            "fallen": [(-3.0 - v[..., 2], 0.3), (-R[..., 2, 2], 0.05)],  # z velocity below -3 m/s, upside down
            "base_tilt": [(roll.abs() - self.max_roll, 0.05), (pitch.abs() - self.max_pitch, 0.05)],
        }

    def termination(self, S1, bodies1, terms: bool = False):
        done = {name: torch.stack([m > 0 for m, _ in conds]).any(0) for name, conds in self._termination_margins(S1, bodies1).items()}
        any_done = torch.stack(list(done.values())).any(0)
        return (any_done, done) if terms else any_done

    def soft_termination(self, S1, bodies1) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts (sigmoid-softened thresholds)."""
        alive = 1.0
        for conds in self._termination_margins(S1, bodies1).values():
            for m, softness in conds:
                alive = alive * (1 - torch.sigmoid(m / softness))
        return 1 - alive

    # ---------------- critic ----------------
    def critic_features(self, S, cmd, scan, xi, times) -> torch.Tensor:
        """Invariant state without the height, command, height scan, foot air / contact times and sim context."""
        return torch.cat((invariant_features(S)[..., 1:], cmd, scan, times.flatten(-2), xi), -1)


class LocomotionWorldModel(WorldModel):
    """:class:`~.networks.WorldModel` on terrain: its inputs are the invariant state without the absolute height, the
    action, and the context ``[xi, height scan]`` (the scan gives the height above the terrain)."""

    def __init__(self, num_joints: int, ctx_dim: int, hidden=(2048, 2048, 2048)):
        super().__init__(12 + 2 * num_joints, num_joints, ctx_dim, hidden)

    def inputs(self, S, a, ctx):
        return torch.cat((invariant_features(S)[..., 1:], a, ctx), -1)


class HIMPolicy(nn.Module):
    """``a = mlp(o_t, HIM estimate(o_{t-9:t}), height scan)``, deterministic.

    The HIM estimator (``rsl_rl.modules.HIMEstimator``: base velocity and a latent from the observation history) is
    trained by its own loss on simulator transitions (:meth:`HIMEstimator.update`); the policy update freezes its
    parameters but differentiates through it.
    """

    def __init__(self, obs_dim: int, scan_dim: int, num_actions: int, hist: int = 10, hidden=(512, 256, 128)):
        super().__init__()
        self.hist = hist
        self.estimator = HIMEstimator(hist, obs_dim)
        est_dim = self.estimator.num_vel + self.estimator.num_latent
        self.mlp = mlp(obs_dim + est_dim + scan_dim, list(hidden), num_actions)
        with torch.no_grad():
            self.mlp[-1].weight.mul_(0.01)
            self.mlp[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.scan_norm = RunningNorm(scan_dim)

    def forward(self, obs_hist: torch.Tensor, scan: torch.Tensor) -> torch.Tensor:
        """obs_hist: (B, hist, obs_dim) noisy observations, newest last; scan: (B, scan_dim) noisy height scan."""
        est = self.estimator.encoder(obs_hist.flatten(-2))
        return run_mlp(self.mlp, torch.cat((self.obs_norm(obs_hist[:, -1]), est, self.scan_norm(scan)), -1))

    def actor_parameters(self) -> list[nn.Parameter]:
        return [p for name, p in self.named_parameters() if not name.startswith("estimator.")]

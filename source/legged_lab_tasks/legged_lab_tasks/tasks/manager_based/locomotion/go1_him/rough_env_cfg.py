# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree Go1 velocity-tracking environment for the Hybrid Internal Model (HIM) pipeline.

Migrated from the NTU thesis legged_gym Go1 environment. This config reuses the standard Isaac Lab Go1 rough-terrain
locomotion setup (robot, rewards, events, terminations) and replaces only the observations with the HIM layout:

- ``policy``: a single 45-d one-step observation stacked over ``HISTORY_LENGTH`` steps (most recent last). This is the
  HIM actor input; the embedded estimator reconstructs the base velocity and a dynamics latent from it.
- ``critic``: privileged observation laid out as ``[base_lin_vel(3), one_step_obs(45), height_scan(...)]``. The leading
  ``base_lin_vel`` and ``one_step_obs`` blocks supply the estimator's supervision targets (see
  :class:`~rsl_rl.modules.HIMEstimator`).
"""

from __future__ import annotations

import math

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.locomotion.velocity.config.go1.rough_env_cfg import UnitreeGo1RoughEnvCfg

from . import mdp

##
# HIM observation layout
##

NUM_ONE_STEP_OBS = 45
"""Dimension of a single one-step observation."""

HISTORY_LENGTH = 10
"""Number of one-step observations stacked for the HIM actor."""


@configclass
class Go1HIMObservationsCfg:
    """Observation specification with a stacked one-step history (policy) and privileged critic observation."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Actor observation: one 45-d one-step term, stacked ``HISTORY_LENGTH`` times (most recent last)."""

        one_step_obs = ObsTerm(
            func=mdp.one_step_obs,
            params={"command_name": "base_velocity", "add_noise": True},
        )

        def __post_init__(self):
            # Noise is applied inside `one_step_obs` (per-component), so the term-level corruption is disabled.
            self.enable_corruption = False
            self.concatenate_terms = True
            # Group-level history stacks the (single) concatenated term per timestep -> per-timestep history blocks.
            self.history_length = HISTORY_LENGTH
            self.flatten_history_dim = True

    @configclass
    class CriticCfg(ObsGroup):
        """Critic (privileged) observation: ``[base_lin_vel(3), one_step_obs(45), height_scan(...)]``."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        one_step_obs = ObsTerm(
            func=mdp.one_step_obs,
            params={"command_name": "base_velocity", "add_noise": False},
        )
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 1.0),
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class Go1HIMRewardsCfg:
    """Reward terms migrated from the NTU thesis legged_gym Go1 config (off-the-shelf subset).

    Weights use the thesis scales directly. Isaac Lab's :class:`RewardManager` multiplies each term by ``step_dt``,
    matching legged_gym's per-second reward convention, so the scales transfer 1:1.

    The ``gait`` (trot) reward is a custom port (see :class:`~...go1_him.mdp.GaitReward`); ``stand_nice`` (-0.1) is
    approximated by ``joint_deviation_l2`` (squared deviation from the default standing pose). The remaining thesis
    rewards still have **no** off-the-shelf Isaac Lab equivalent and are intentionally omitted (they would also need
    custom functions): ``joint_power`` (-2e-5), ``feet_stumble`` (-1).
    """

    # -- task: velocity tracking (tracking_sigma = 0.25 -> std = sqrt(0.25))
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=1.0, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.5, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )

    # -- penalties
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-0.2)  # thesis: orientation
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)  # thesis: dof_acc
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    joint_deviation_l2 = RewTerm(func=mdp.joint_deviation_l2, weight=-0.1)  # thesis: stand_nice (default-pose approx.)
    base_height_l2 = RewTerm(
        func=mdp.base_height_l2_clipped,  # inf-safe (masks missed rays) + thesis height clip
        weight=-5.0,
        params={"target_height": 0.3, "sensor_cfg": SceneEntityCfg("height_scanner"), "clip_height": 1.0},
    )

    # -- feet
    feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight=1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "base_velocity",
            "threshold": 0.3,
        },
    )
    feet_slide = RewTerm(  # thesis: feet_slip
        func=mdp.feet_slide,
        weight=-0.01,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        },
    )

    # -- gait (custom port of the thesis trot-gait symmetry reward)
    gait = RewTerm(
        func=mdp.GaitReward,
        weight=-0.01,
        params={"gait_type": "trot", "asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class Go1HIMRoughEnvCfg(UnitreeGo1RoughEnvCfg):
    """Go1 rough-terrain velocity tracking with HIM observations and migrated thesis rewards."""

    observations: Go1HIMObservationsCfg = Go1HIMObservationsCfg()

    def __post_init__(self):
        # Reuse the standard Go1 rough setup (robot, events, terminations, terrain, height scanner @ trunk).
        super().__post_init__()
        # Values this task was trained with while they were local edits of IsaacLab's velocity_env_cfg.py and
        # UNITREE_GO1_CFG (upstream: lin_vel_x (-1, 1), ang_vel_z (-1, 1), fixed friction 0.8/0.6, hips +-0.1).
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 2.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-3.14, 3.14)
        self.events.physics_material.params["static_friction_range"] = (0.8, 1.2)
        self.events.physics_material.params["dynamic_friction_range"] = (0.6, 0.8)
        self.scene.robot.init_state.joint_pos.update({".*L_hip_joint": 0.0, ".*R_hip_joint": 0.0})
        # Replace the standard reward set with the migrated thesis Go1 rewards (off-the-shelf subset).
        self.rewards = Go1HIMRewardsCfg()
        # Terminate on bad base orientation (angle between projected gravity and -z) instead of base contact.
        self.terminations.bad_ori = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": math.pi / 2})
        self.terminations.base_contact = None


@configclass
class Go1HIMRoughEnvCfg_PLAY(Go1HIMRoughEnvCfg):
    """Reduced-scale play configuration with observation noise disabled."""

    def __post_init__(self):
        super().__post_init__()

        # Smaller scene for play.
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False

        # Disable observation noise for play (deterministic policy view).
        self.observations.policy.one_step_obs.params["add_noise"] = False

        # Remove disturbance events.
        self.events.base_external_force_torque = None
        self.events.push_robot = None

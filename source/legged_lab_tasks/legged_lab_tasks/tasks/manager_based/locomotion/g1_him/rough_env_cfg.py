# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 velocity-tracking environment for the Hybrid Internal Model (HIM) pipeline.

This is the standard G1 rough-terrain task (:class:`~...config.g1.rough_env_cfg.G1RoughEnvCfg`) with only the learning
pipeline swapped from PPO to HIM:

- the observations are replaced with the HIM layout -- a single fixed-layout one-step observation given a group-level
  history (the actor input) plus a privileged critic observation that prepends the true base linear velocity for the
  estimator's supervision;
- the agent (see ``agents/rsl_rl_him_cfg.py``) uses ``rsl_rl.models:HIMActor`` + ``rsl_rl.algorithms:HIMPPO``.

Everything else -- robot (G1, 37 DOF), rewards, events, terminations, commands -- is inherited unchanged from the G1
PPO task. The G1 controls all 37 joints, so the one-step observation is ``3 + 3 + 3 + 37 + 37 + 37 = 120``-dimensional.
"""

from __future__ import annotations

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.rough_env_cfg import G1RoughEnvCfg

from . import mdp

##
# HIM observation layout
##

NUM_ONE_STEP_OBS = 120
"""Dimension of a single one-step observation (= 3 + 3 + 3 + 37 + 37 + 37 over the G1's 37 actioned joints)."""

HISTORY_LENGTH = 10
"""Number of one-step observations stacked for the HIM actor."""


@configclass
class G1HIMObservationsCfg:
    """Observation specification with a stacked one-step history (policy) and a privileged critic observation."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Actor observation: one 120-d one-step term, stacked ``HISTORY_LENGTH`` times (most recent last)."""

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
        """Critic (privileged) observation: ``[base_lin_vel(3), one_step_obs(120), height_scan(...)]``."""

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


##
# Environment configuration
##


@configclass
class G1HIMRoughEnvCfg(G1RoughEnvCfg):
    """G1 rough-terrain velocity tracking with HIM observations and the standard G1 humanoid rewards."""

    observations: G1HIMObservationsCfg = G1HIMObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        # Friction randomization this task was trained with while it was a local edit of IsaacLab's
        # velocity_env_cfg.py (upstream: fixed 0.8 static / 0.6 dynamic).
        self.events.physics_material.params["static_friction_range"] = (0.8, 1.2)
        self.events.physics_material.params["dynamic_friction_range"] = (0.6, 0.8)


@configclass
class G1HIMRoughEnvCfg_PLAY(G1HIMRoughEnvCfg):
    """Reduced-scale play configuration with observation noise disabled."""

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.episode_length_s = 40.0
        # spawn the robot randomly in the grid (instead of their terrain levels)
        self.scene.terrain.max_init_terrain_level = None
        # reduce the number of terrains to save memory
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False

        self.commands.base_velocity.ranges.lin_vel_x = (1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)

        # disable observation noise for play (deterministic policy view)
        self.observations.policy.one_step_obs.params["add_noise"] = False

        # remove disturbance events
        self.events.base_external_force_torque = None
        self.events.push_robot = None

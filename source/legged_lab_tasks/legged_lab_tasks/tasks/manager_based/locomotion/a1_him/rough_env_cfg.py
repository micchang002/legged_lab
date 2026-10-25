# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree A1 version of :class:`~..go2_him.rough_env_cfg.Go2HIMRoughEnvCfg`.

Only the robot changes:

- **Robot**: :obj:`UNITREE_A1_CFG` (root body ``trunk``) with the Go2 HIM joint PD gains (Kp 40, Kd 1, also WMP
  ``a1_amp``) and the A1's own motor limits (33.5 Nm, 21 rad/s).
- **Depth camera**: WMP ``a1_amp`` front camera position on the trunk, with the Go2 HIM pitch and randomization.
- **AMP**: WMP's A1 clips are stored in FL, FR, RL, RR leg order (Isaac Gym order), so AMP states are read in it.

On top of the Go2 HIM rewards, A1 adds ``feet_below_gap`` (:class:`~..go2_him.mdp.FeetBelowGap`) and
``obstacle_bound_gait`` (:class:`~..go2_him.mdp.ObstacleBoundGait`).
"""

from __future__ import annotations

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_assets.robots.unitree import UNITREE_A1_CFG  # isort: skip

from ..go2_him import mdp
from ..go2_him.rough_env_cfg import Go2HIMRoughEnvCfg
from ..go2_him.wmp_amp_terrains import wmp_terrain_cfg

A1_MOTION_JOINTS = [f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR") for joint in ("hip", "thigh", "calf")]
"""Joint order of WMP's A1 reference clips."""

A1_DEPTH_CAMERA_POS = (0.27, 0.0, 0.03)
"""Nominal camera position in the A1 ``trunk`` frame (m), from WMP ``a1_amp``. Match this to the real mount."""


@configclass
class A1HIMRoughEnvCfg(Go2HIMRoughEnvCfg):
    """A1 parkour-terrain velocity tracking with HIM + depth observations and WMP A1 AMP."""

    amp_motion_joints: list[str] = A1_MOTION_JOINTS

    def __post_init__(self):
        super().__post_init__()

        legs = UNITREE_A1_CFG.actuators["base_legs"].replace(stiffness=40.0, damping=1.0)
        self.scene.robot = UNITREE_A1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot", actuators={"base_legs": legs})

        # The A1 root body is "trunk" (Go2: "base").
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/trunk"
        self.scene.depth_camera.prim_path = "{ENV_REGEX_NS}/Robot/trunk"
        self.scene.depth_camera.offset.pos = A1_DEPTH_CAMERA_POS
        self.events.randomize_camera_mount.params["nominal_pos"] = A1_DEPTH_CAMERA_POS
        self.events.add_base_mass.params["asset_cfg"].body_names = "trunk"
        self.events.base_external_force_torque.params["asset_cfg"].body_names = "trunk"
        self.terminations.base_contact.params["sensor_cfg"].body_names = "trunk"

        # A1 only (not in WMP): metres the feet sink below the platform rim into a gap, summed over feet and capped
        # at 0.3 m each; at -5, one foot 0.2 m down costs as much as one feet_edge contact.
        # self.rewards.feet_below_gap = RewTerm(
        #     func=mdp.FeetBelowGap,
        #     weight=-5.0,
        #     params={
        #         "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        #         "terrain_names": ("gap",),
        #         "foot_radius": 0.02,  # A1 foot sphere
        #     },
        # )
        # A1 only: while the trunk is within 0.5 m (along x) of a height change over 0.3 m on a high-platform (pit)
        # or gap tile, penalize FL-FR and RL-RR thigh/calf angle differences, so the legs of each pair move together
        # (hop). Trotting gives an error of roughly 1, i.e. about -0.01 per step at this weight.
        self.rewards.obstacle_bound_gait = RewTerm(
            func=mdp.ObstacleBoundGait,
            weight=-10.0,
            params={"terrain_names": ("pit", "gap"), "zone_radius": 0.3, "height_diff": 0.3},
        )


@configclass
class A1HIMRoughEnvCfg_PLAY(A1HIMRoughEnvCfg):
    """Reduced-scale play configuration with observation noise disabled."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        self.scene.terrain.terrain_generator = wmp_terrain_cfg(num_rows=5)
        self.curriculum.terrain_levels = None

        self.observations.policy.one_step_obs.params["add_noise"] = False
        self.observations.depth.depth_image.params["add_noise"] = False

        self.events.base_external_force_torque = None
        self.events.push_robot = None

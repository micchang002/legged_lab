# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree Go2 vision + proprioception HIM environment, following RENet (Zhang et al., RA-L 2025, arXiv:2509.09283).

Adapted from the Go1 HIM task. On top of the standard Isaac Lab Go2 rough-terrain setup this config adds:

- **Commands**: forward speeds in ``[0.4, 1.0]`` with world +X heading, following the direction of every WMP course;
  tracking uses the WMP ``a1_amp`` clipped exponential reward.
- **Terrains**: the WMP ``a1_amp`` terrain curriculum and proportions (see :mod:`legged_lab_tasks.terrains`), with
  WMP's spawn rule (no y offset on gap and tilt tiles).
- **Terminations**: the failure rules from ``WM_loco/wmp_go2``.
- **Rewards**: WMP ``a1_amp`` terms mixed with RENet terms (see :class:`Go2HIMRewardsCfg`), with the summed task
  reward clipped at zero (WMP ``only_positive_rewards``).
- **AMP**: the training algorithm adds WM_loco's learned motion-style reward using Go2 hop/trot reference clips
  (configured in ``agents/rsl_rl_him_cfg.py``). The Gym environment (:class:`~legged_lab_tasks.amp.AMPEnv`) captures
  terminal motion states before reset.
- **RealSense D435 depth camera**: a ray-caster camera on the head (10 Hz, 2 m range) with RENet's randomization
  (distance + Gaussian noise, mounting-pose perturbation, edge crop + resize to 48x64, last 2 frames).

Observation groups:

- ``policy``: a single 45-d one-step observation stacked over ``HISTORY_LENGTH`` steps (most recent last). Consumed by
  the HIM estimator, which reconstructs the base velocity and a dynamics latent from it.
- ``depth``: ``(2, 48, 64)`` stack of the last two processed depth frames, encoded by the actor's CNN.
- ``critic``: privileged observation laid out as ``[base_lin_vel(3), one_step_obs(45), height_scan(...)]``. The leading
  ``base_lin_vel`` and ``one_step_obs`` blocks supply the estimator's supervision targets (see
  :class:`~rsl_rl.modules.HIMEstimator`).
"""

from __future__ import annotations

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import RayCasterCameraCfg, patterns
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import MySceneCfg

from legged_lab_tasks import mdp
from legged_lab_tasks.terrains import wmp_terrain_cfg

MOTION_JOINTS = [f"{leg}_{joint}_joint" for leg in ("FR", "FL", "RR", "RL") for joint in ("hip", "thigh", "calf")]
"""Joint order of the Go2 AMP reference clips (FR, FL, RR, RL)."""

##
# HIM observation layout
##

NUM_ONE_STEP_OBS = 45
"""Dimension of a single one-step observation."""

HISTORY_LENGTH = 10
"""Number of one-step observations stacked for the HIM actor (RENet: H1 = 10)."""

##
# RealSense D435 depth camera
##

DEPTH_CAMERA_POS = (0.33, 0.0, 0.05)
"""Nominal camera position in the Go2 ``base`` frame (m). Match this to the real mount."""

DEPTH_CAMERA_PITCH_DEG = 30.0
"""Nominal downward pitch of the camera (deg). Match this to the real mount."""

DEPTH_RAW_WIDTH, DEPTH_RAW_HEIGHT = 106, 60
"""Ray-cast resolution: the D435 848x480 depth stream downscaled by 8."""

DEPTH_RAW_HORIZONTAL_FOV_DEG = 58.0
"""Horizontal field of view of the raw depth image, before cropping (deg)."""

_DEPTH_FOCAL_LENGTH_PX = DEPTH_RAW_WIDTH / (2.0 * math.tan(math.radians(DEPTH_RAW_HORIZONTAL_FOV_DEG) / 2.0))
DEPTH_INTRINSICS = [
    _DEPTH_FOCAL_LENGTH_PX, 0.0, DEPTH_RAW_WIDTH / 2.0,
    0.0, _DEPTH_FOCAL_LENGTH_PX, DEPTH_RAW_HEIGHT / 2.0,
    0.0, 0.0, 1.0,
]
"""Centered pinhole intrinsics with square pixels and the configured raw horizontal field of view."""

DEPTH_MAX = 2.0
"""Depth range cap (m)."""

DEPTH_CROP = (2, 2, 4, 4)
"""Pixels cropped from the (top, bottom, left, right) edges of the raw image before resizing."""

DEPTH_OUTPUT_SIZE = (48, 64)
"""Processed depth image size (height, width) fed to the policy."""

DEPTH_NUM_FRAMES = 2
"""Number of stacked depth frames (RENet: H2 = 2)."""

_HALF_PITCH = math.radians(DEPTH_CAMERA_PITCH_DEG) / 2.0


##
# Scene
##


@configclass
class Go2HIMSceneCfg(MySceneCfg):
    """Locomotion scene with a head-mounted RealSense-like ray-caster depth camera."""

    depth_camera = RayCasterCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        mesh_prim_paths=["/World/ground"],
        update_period=0.1,  # 10 Hz, as in the RENet camera/estimator pipeline
        offset=RayCasterCameraCfg.OffsetCfg(
            pos=DEPTH_CAMERA_POS,
            # "world" convention (forward +X, up +Z); positive pitch about +Y looks down.
            rot=(math.cos(_HALF_PITCH), 0.0, math.sin(_HALF_PITCH), 0.0),
            convention="world",
        ),
        data_types=["distance_to_image_plane"],
        max_distance=DEPTH_MAX,
        depth_clipping_behavior="max",
        pattern_cfg=patterns.PinholeCameraPatternCfg.from_intrinsic_matrix(
            intrinsic_matrix=DEPTH_INTRINSICS, width=DEPTH_RAW_WIDTH, height=DEPTH_RAW_HEIGHT
        ),
        debug_vis=False,
    )


##
# MDP
##


@configclass
class Go2HIMObservationsCfg:
    """HIM proprioceptive history (policy), depth frames (depth) and privileged critic observation."""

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
    class DepthCfg(ObsGroup):
        """Actor depth observation: last ``DEPTH_NUM_FRAMES`` processed depth frames, shape ``(F, H, W)``."""

        depth_image = ObsTerm(
            func=mdp.DepthImage,
            params={
                "sensor_cfg": SceneEntityCfg("depth_camera"),
                "max_depth": DEPTH_MAX,
                "crop": DEPTH_CROP,
                "output_size": DEPTH_OUTPUT_SIZE,
                "num_frames": DEPTH_NUM_FRAMES,
                "add_noise": True,
                "distance_noise": 0.01,  # 1% random distance noise
                "gaussian_noise_std": 0.1,  # Gaussian noise with variance 0.01
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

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
    depth: DepthCfg = DepthCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class Go2HIMRewardsCfg:
    """Reward set mixing WMP ``a1_amp`` and RENet (footnote 1 of the paper) terms.

    Velocity tracking, stuck, collision, action rate, feet air time, pose deviation and effort follow WMP
    ``a1_amp`` (``legged_gym/envs/a1/a1_amp_config.py``). The remaining terms keep the RENet scales. Both legged_gym
    and the Isaac Lab reward manager multiply each weight by ``step_dt``, so the WMP scales are used directly.
    RENet additionally enforces joint position/velocity/torque limits as NP3O constraints; that constrained-RL
    machinery is not ported, and ``dof_pos_limits`` is a plain-penalty stand-in for it.
    """

    # -- task (WMP: tracking_sigma = 0.15, lin_vel_clip = 0.1)
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_clipped_exp,
        weight=1.5,
        params={"command_name": "base_velocity", "std": math.sqrt(0.15), "clip": 0.1},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.5, params={"command_name": "base_velocity", "std": math.sqrt(0.15)}
    )

    stuck = RewTerm(func=mdp.stuck, weight=-1.0, params={"command_name": "base_velocity", "command_threshold": 0.1})
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)
    # ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    # WMP: penalize_contacts_on = ["thigh", "calf"] at > 0.1 N; base contact terminates instead
    collision = RewTerm(
        func=mdp.undesired_contacts_current,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_thigh|.*_calf"),
            "threshold": 0.1,
        },
    )
    torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-4)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.03)
    # WMP dof_error: L2 deviation of all joints from the default pose
    dof_error_l2 = RewTerm(func=mdp.joint_deviation_l2, weight=-0.04)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    # flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-1.0)

    # -- feet: reward steps with an air time longer than 0.5 s
    feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight=0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "base_velocity",
            "threshold": 0.5,
        },
    )

    # -- WMP terrain-specific terms
    # feet on terrain edges (gap/pit tiles above level 3), weight ramped 0.1x -> 1x over iterations 4000-10000
    feet_edge = RewTerm(
        func=mdp.FeetEdge,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "terrain_names": ("gap", "pit"),
            "min_level": 3,
            "curriculum": (4000, 10000, 0.1, 1.0),
            "num_steps_per_env": 24,
        },
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "terrain_names": ("gap", "pit"),
            "min_level": 3,
        },
    )
    cheat = RewTerm(func=mdp.cheat, weight=-1.0, params={"exclude_terrain_names": ("rough_flat",)})


@configclass
class Go2HIMRoughEnvCfg(UnitreeGo2RoughEnvCfg):
    """Go2 parkour-terrain velocity tracking with HIM + depth observations (RENet-style)."""

    scene: Go2HIMSceneCfg = Go2HIMSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: Go2HIMObservationsCfg = Go2HIMObservationsCfg()

    only_positive_rewards: bool = True
    """Clip the summed task reward of each step at zero (WMP ``only_positive_rewards``), see
    :class:`~legged_lab_tasks.amp.AMPEnv`."""

    amp_motion_joints: list[str] = MOTION_JOINTS
    """Joint order of the AMP reference clips; the environment reads AMP states in this order."""

    def __post_init__(self):
        # Reuse the standard Go2 rough setup (robot, events, height scanner @ base).
        super().__post_init__()

        legs = self.scene.robot.actuators["base_legs"].replace(
            stiffness=40.0,
            damping=1.0,
            effort_limit=40.0,
            saturation_effort=45.0,
            velocity_limit={".*_hip_joint": 52.4, ".*_thigh_joint": 30.1, ".*_calf_joint": 30.1},
        )
        self.scene.robot.actuators = {**self.scene.robot.actuators, "base_legs": legs}

        # WMP a1_amp terrain: 10 levels x 20 columns of 8 x 8 m tiles, start at level zero.
        self.scene.terrain.terrain_generator = wmp_terrain_cfg()
        self.scene.terrain.max_init_terrain_level = 0
        # Stairs, pit blocks and tilt/crawl boxes create more contact patches than the base 10 * 2**15 buffer
        # (PhysX asked for ~370k with 4096 envs).
        self.sim.physx.gpu_max_rigid_patch_count = 2**20

        # Every WMP course runs along world +X. Use the former track-command range
        # on all courses, also during play (WMP a1_amp also uses heading 0).
        self.commands.base_velocity = mdp.UniformVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(10.0, 10.0),
            rel_standing_envs=0.0,
            rel_heading_envs=1.0,
            heading_command=True,
            heading_control_stiffness=0.5,
            debug_vis=True,
            ranges=mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(0.3, 1.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(-1.0, 1.0), heading=(0.0, 0.0)
            ),
        )

        # -- rewards
        self.rewards = Go2HIMRewardsCfg()

        # -- events: WMP spawn, within 1 m of the tile origin (x only on gap/tilt tiles), facing world +X
        self.events.reset_base.func = mdp.reset_root_state_wmp
        self.events.reset_base.params["pose_range"] = {"x": (-1.0, 1.0), "y": (-1.0, 1.0), "yaw": (0.0, 0.0)}
        self.events.reset_base.params["centerline_terrain_names"] = ("gap", "tilt")
        # -- events: camera mounting-pose randomization (+-1 cm, +-5 deg pitch/yaw)
        self.events.randomize_camera_mount = EventTerm(
            func=mdp.randomize_camera_mount,
            mode="reset",
            params={
                "sensor_cfg": SceneEntityCfg("depth_camera"),
                "nominal_pos": DEPTH_CAMERA_POS,
                "nominal_pitch_deg": DEPTH_CAMERA_PITCH_DEG,
                "pos_range": 0.01,
                "angle_range_deg": 5.0,
            },
        )
        self.events.physics_material.params["static_friction_range"] = (0.6, 1.2)
        self.events.physics_material.params["dynamic_friction_range"] = (0.4, 1.2)

        # WMP a1_amp terminations: 20 s timeout and base contact (1 N) are inherited; add its fall rule and the
        # velocity violation. No sideways termination: WMP a1_amp has none.
        # WMP's A1 trunk collision box is extended forward to x = +0.29 m over the head, so a head hit is a base
        # contact there. Go2 has separate Head_upper/Head_lower bodies (fixed to base): include them explicitly.
        self.terminations.base_contact.params["sensor_cfg"].body_names = "base|Head_.*"
        self.terminations.fallen = DoneTerm(func=mdp.wmp_amp_fall)
        self.terminations.vel_violate = DoneTerm(
            func=mdp.wmp_amp_vel_violate, params={"command_name": "base_velocity", "max_error": 1.5, "min_level": 3}
        )


@configclass
class Go2HIMRoughEnvCfg_PLAY(Go2HIMRoughEnvCfg):
    """Reduced-scale play configuration with observation noise disabled."""

    def __post_init__(self):
        super().__post_init__()

        # Smaller scene for play.
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        self.scene.terrain.terrain_generator = wmp_terrain_cfg(num_rows=5)
        self.curriculum.terrain_levels = None

        # Disable observation noise for play (deterministic policy view).
        self.observations.policy.one_step_obs.params["add_noise"] = False
        self.observations.depth.depth_image.params["add_noise"] = False

        # Remove disturbance events.
        self.events.base_external_force_torque = None
        self.events.push_robot = None

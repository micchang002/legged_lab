# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree H2 velocity-tracking environment for the Hybrid Internal Model (HIM) pipeline.

This combines the two requested references:

- **HIM pipeline (like ``go1_him``)**: the observations are replaced with the HIM layout -- a single fixed-layout
  one-step observation given a group-level history (the actor input) plus a privileged critic observation that
  prepends the true base linear velocity for the estimator's supervision. The HIM actor/algorithm themselves live in
  ``rsl_rl`` (``HIMActor`` / ``HIMPPO``); see ``agents/rsl_rl_him_cfg.py``.
- **AMP (like ``go2_him``)**: the training algorithm adds a learned motion-style reward from H2 reference clips
  retargeted with soma-retargeter (:data:`AMP_MOTION_FILES`, configured in ``agents/rsl_rl_him_cfg.py``). The
  discriminator is conditioned on a motion class per robot, given by the robot's terrain (:data:`AMP_TERRAIN_CLASSES`).
  The Gym environment (:class:`~legged_lab_tasks.amp.ConditionalAMPEnv`) captures terminal motion states before reset
  and labels every robot with its motion class.
- **Rewards**: H1-style humanoid terms (biped feet-air-time, feet-slide, joint-deviation posture penalties, ...),
  adapted to H2 joint/body names, with weights of shared active terms aligned to TienKung-Lab.

The H2 has 31 DOF, but the policy controls only 18 of them (the legs plus shoulder-pitch, shoulder-roll and elbow); the waist, head,
shoulder yaw and wrists are locked at 0 (position limits [0, 0]). The one-step observation is the 18 actioned joints'
proprioception only: ``3 + 3 + 3 + 18 + 18 + 18 = 63``-dimensional, stacked into the HIM history (the estimator's
input/target). The actor also consumes depth images through a CNN; height scans are reserved for the critic. The leg chain is ``knee -> ankle_roll -> ankle_pitch``, so the foot (kinematic
leaf) body is ``*_ankle_pitch_link``.
"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCameraCfg, patterns
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.utils import configclass
import math
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    LocomotionVelocityRoughEnvCfg,
    RewardsCfg,
)

from legged_lab_tasks.data import DATA_DIR

from . import mdp
from .terrains import wmp_go1_terrain_cfg

##
# Pre-defined configs
##
from legged_lab_tasks.assets import H2_CFG  # isort: skip


##
# Action / observation joint set
##

# Joints the policy actually controls (18): the legs (hip yaw/roll/pitch, knee, ankle pitch/roll) plus the arm
# shoulder-pitch, shoulder-roll and elbow. Everything else -- waist (3), head (2), shoulder yaw (2) and wrists (6) -- is locked
# at 0 (see LOCKED_JOINT_NAMES) and is excluded from both the action space and the proprioceptive observation,
# so observations and actions stay in 1:1 correspondence (as in the Go1 HIM env).
ACTION_JOINT_NAMES = [
    ".*_hip_yaw_joint",
    ".*_hip_roll_joint",
    ".*_hip_pitch_joint",
    ".*_knee_joint",
    ".*_ankle_pitch_joint",
    ".*_ankle_roll_joint",
    ".*_shoulder_pitch_joint",
    ".*_shoulder_roll_joint",
    ".*_elbow_joint",
]

# Joints the policy does not control (13): locked at 0 by setting both position limits to 0 at startup.
LOCKED_JOINT_NAMES = [
    "waist_.*_joint",
    "head_.*_joint",
    ".*_shoulder_yaw_joint",
    ".*_wrist_.*_joint",
]


##
# AMP reference motions (soma-retargeter CSV clips)
##

AMP_MOTION_JOINTS = [
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in (
        "hip_pitch",
        "hip_roll",
        "hip_yaw",
        "knee",
        "ankle_pitch",
        "ankle_roll",
        "shoulder_pitch",
        "shoulder_roll",
        "elbow",
    )
]
"""The 18 actioned joints, in AMP feature order (``obs_dim = 2 * 18 + 6 = 42``). The waist, head, shoulder yaw and
wrists are locked at 0, so they are left out."""

AMP_MOTION_DIR = str(DATA_DIR / "motions" / "h2_retarget")
AMP_MOTION_FILES = {
    "walk_forward": [f"{AMP_MOTION_DIR}/walk_forward.csv"],
    "stair_up": [f"{AMP_MOTION_DIR}/stair_up.csv"],
    "cross_gap": [f"{AMP_MOTION_DIR}/cross_gap.csv"],
}
"""Reference clips per motion class. The key order is the one-hot order."""

AMP_MOTION_CLASSES = list(AMP_MOTION_FILES)

H1_TERRAIN_MOTION_CLASSES = ["walk_forward", "stair_up"]
"""Motion classes (one-hot order) of the H1-terrain task: its terrain has no gaps, so ``cross_gap`` is left out."""

AMP_TERRAIN_CLASSES = {
    "rough_slope_up": "walk_forward",
    "rough_slope_down": "walk_forward",
    "stairs_up": "stair_up",
    "stairs_down": "walk_forward",  # no stair-descent clip; plain walking is the closer style
    "discrete": "walk_forward",
    "gap": "cross_gap",
    "continuous_gap": "cross_gap",
    "bream": "cross_gap",
    "stairs_cliff": "stair_up",
    "stepping_one_bridge": "walk_forward",
    "rough_flat": "walk_forward",
}
"""Motion class of each sub-terrain of ``terrains.py``. Terrains not listed use :data:`AMP_DEFAULT_CLASS`."""

AMP_DEFAULT_CLASS = "walk_forward"
"""Motion class of robots on unlisted terrains or without a terrain curriculum (e.g. the flat task)."""

DEFAULT_MOTION_FPS = 30.0  # kimodo/outputs/h2_*.bvh: Frame Time 1/30 s


##
# HIM observation layout
##

NUM_ONE_STEP_OBS = 9 + 3 * len(AMP_MOTION_JOINTS)
"""Dimension of a single proprioceptive one-step observation: 3 + 3 + 3 + 18 + 18 + 18 over the 18 actioned joints.
The actor's exteroception is the ``depth`` group (CNN-encoded, bypassing the HIM estimator); height scans are
critic-only."""

HISTORY_LENGTH = 10
"""Number of one-step observations stacked for the HIM actor."""


##
# RealSense D435 belly depth camera (go2_him_sim2sim/h2_him/depth.py)
##

DEPTH_CAMERA_POS = (0.135, 0.0, 0.070)
"""Optical centre in the ``torso_link`` frame (m): the sim2sim mount at (0.125, 0, 0.08) plus its 0.014 m lens offset
along the 45 deg down optical axis."""

DEPTH_CAMERA_PITCH_DEG = 45.0
"""Downward pitch of the optical axis (deg), as the sim2sim mount."""

DEPTH_RAW_WIDTH, DEPTH_RAW_HEIGHT = 106, 60
"""Ray-cast resolution: the D435 848x480 depth stream downscaled by 8 (as in Go2 HIM)."""

DEPTH_HORIZONTAL_FOV_DEG, DEPTH_VERTICAL_FOV_DEG = 87.0, 58.0
"""Nominal D435 depth field of view, as the sim2sim camera."""

DEPTH_INTRINSICS = [
    DEPTH_RAW_WIDTH / (2.0 * math.tan(math.radians(DEPTH_HORIZONTAL_FOV_DEG) / 2.0)), 0.0, DEPTH_RAW_WIDTH / 2.0,
    0.0, DEPTH_RAW_HEIGHT / (2.0 * math.tan(math.radians(DEPTH_VERTICAL_FOV_DEG) / 2.0)), DEPTH_RAW_HEIGHT / 2.0,
    0.0, 0.0, 1.0,
]
"""Centred pinhole intrinsics giving the D435 depth FOV at the raw resolution (fx != fy, as the sim2sim camera)."""

DEPTH_MAX = 3.0
"""Depth range cap (m). Longer than Go2 HIM's 2 m: the camera sits about 1 m higher."""

DEPTH_CROP = (2, 2, 4, 4)
"""Pixels cropped from the (top, bottom, left, right) edges of the raw image before resizing (as in Go2 HIM)."""

DEPTH_OUTPUT_SIZE = (48, 64)
"""Processed depth image size (height, width) fed to the policy (as in Go2 HIM)."""

DEPTH_NUM_FRAMES = 2
"""Number of stacked depth frames (as in Go2 HIM)."""

STAIR_TERRAINS = ("stairs_up", "stairs_down", "stairs_cliff")
"""wmp_go1 stair sub-terrains, whose robots get forward-only velocity commands."""


@configclass
class H2HIMObservationsCfg:
    """Actor proprioceptive history and depth images, with height scans only in the privileged critic observation."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Actor proprio history: one 63-d (proprioception-only) one-step term, stacked ``HISTORY_LENGTH`` times."""

        one_step_obs = ObsTerm(
            func=mdp.one_step_obs,
            params={
                "command_name": "base_velocity",
                "add_noise": True,
                "joint_asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINT_NAMES),
            },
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
        """Critic (privileged) observation: ``[base_lin_vel(3), one_step_obs(63 proprio), height_scan(187 full grid)]``."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        one_step_obs = ObsTerm(
            func=mdp.one_step_obs,
            params={
                "command_name": "base_velocity",
                "add_noise": False,
                "joint_asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINT_NAMES),
                # Proprio-only: must match the policy one-step layout so the HIM estimator's target (critic[3:3+63])
                # lines up. The height scan is provided separately (full grid below).
            },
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
    @configclass
    class DepthCfg(ObsGroup):
        """Actor depth input: the last ``DEPTH_NUM_FRAMES`` processed D435 frames, shape ``(F, H, W)``, encoded by the
        actor's CNN (processing as in Go2 HIM)."""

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

    depth: DepthCfg = DepthCfg()
    critic: CriticCfg = CriticCfg()


##
# Rewards (H1-style terms with shared active weights aligned to TienKung-Lab)
##


@configclass
class H2Rewards(RewardsCfg):
    """H2 humanoid terms with TienKung-Lab weights where both tasks have an active term.

    H2 joint selections and reward functions are retained, including continuous posture penalties and ankle-only
    joint limits. Biped air time remains H2-specific; disabled terms stay disabled.
    """

    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    stand_still = RewTerm(
        func=mdp.stand_still_joint_deviation_l1,
        weight=-0.12,
        params={
            "command_name": "base_velocity",
            "command_threshold": 0.15,
            "asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINT_NAMES),
        },
    )
    lin_vel_z_l2 = None
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_world_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=0.25,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_pitch_link"),
            "threshold": 0.4,
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_pitch_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_pitch_link"),
        },
    )
    # Penalize ankle joint limits
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"])},
    )
    # Penalize deviation from default of the joints that are not essential for locomotion
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.15,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw_joint", ".*_hip_roll_joint"])},
    )
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*_joint"]
            )
        },
    )
    # Penalize the feet getting too close together (foot body is *_ankle_pitch_link for H2).
    feet_too_near = RewTerm(
        func=mdp.feet_too_near_humanoid,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=[".*_ankle_pitch_link"]), "threshold": 0.2},
    )
    # Penalize feet hitting vertical surfaces (stair risers, gap edges, block sides), as wmp_go1 (weight -1.0).
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-2.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_pitch_link")},
    )


##
# Environment configuration
##


@configclass
class H2HIMRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    """H2 rough-terrain velocity tracking with HIM observations and H1-style humanoid rewards."""

    rewards: H2Rewards = H2Rewards()
    observations: H2HIMObservationsCfg = H2HIMObservationsCfg()

    amp_motion_joints: list[str] = AMP_MOTION_JOINTS
    """Joint order of the AMP features; the environment reads AMP states in this order."""

    amp_motion_classes: list[str] = AMP_MOTION_CLASSES
    """AMP motion classes, in one-hot order. The runner's ``amp_cfg.motion_files`` must give clips for each."""

    amp_terrain_classes: dict[str, str] = AMP_TERRAIN_CLASSES
    """Motion class of the robots on each sub-terrain; the AMP discriminator is conditioned on it."""

    amp_default_class: str = AMP_DEFAULT_CLASS
    """Motion class of robots on unlisted terrains or without a terrain curriculum."""

    only_positive_rewards: bool = True
    """Clip each step's summed task reward at zero, as WMP / Go2 HIM (applied in ``AMPEnv.step``; the AMP style
    reward is added afterwards by the algorithm)."""

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Friction randomization this task was trained with while it was a local edit of IsaacLab's
        # velocity_env_cfg.py (upstream: fixed 0.8 static / 0.6 dynamic).
        self.events.physics_material.params["static_friction_range"] = (0.8, 1.2)
        self.events.physics_material.params["dynamic_friction_range"] = (0.6, 0.8)

        # Scene -- swap in the H2 robot and attach the height scanner to the torso (as for H1).
        self.scene.robot = H2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        if self.scene.height_scanner:
            self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/torso_link"

        # wmp_go1 terrain (see terrains.py): 10 levels x 15 columns of 8 x 8 m tiles.
        self.scene.terrain.terrain_generator = wmp_go1_terrain_cfg()
        # Cliffs, pits and stairs create more contact patches than the base 10 * 2**15 buffer.
        self.sim.physx.gpu_max_rigid_patch_count = 2**20

        # RealSense D435 on the belly, 45 deg down, as in the sim2sim scene (go2_him_sim2sim/h2_him/depth.py).
        # Ray-cast at 10 Hz like Go2 HIM; mount pose randomized on reset (events.randomize_camera_mount).
        half_pitch = math.radians(DEPTH_CAMERA_PITCH_DEG) / 2.0
        self.scene.depth_camera = RayCasterCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/torso_link",
            mesh_prim_paths=["/World/ground"],
            update_period=0.1,
            offset=RayCasterCameraCfg.OffsetCfg(
                pos=DEPTH_CAMERA_POS,
                # "world" convention (forward +X, up +Z); positive pitch about +Y looks down.
                rot=(math.cos(half_pitch), 0.0, math.sin(half_pitch), 0.0),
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

        # Actions -- the policy controls only the 18 joints in ACTION_JOINT_NAMES (legs + shoulder-pitch/roll + elbow); the
        # waist, head, shoulder yaw and wrists are locked below. (Keeps obs/actions 1:1.)
        self.actions.joint_pos.joint_names = ACTION_JOINT_NAMES
        # Lock all other joints at 0 (position limits [0, 0]).
        self.events.lock_unused_joints = EventTerm(
            func=mdp.lock_joints,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=LOCKED_JOINT_NAMES)},
        )

        # Randomization
        # Push: set the root xy velocity to U(-0.4, 0.4) m/s every 10-15 s.
        self.events.push_robot.params["velocity_range"] = {"x": (-0.4, 0.4), "y": (-0.4, 0.4)}
        self.events.add_base_mass = None
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.events.base_external_force_torque.params["asset_cfg"].body_names = [".*torso_link"]
        # WMP spawn, facing world +X (every course runs along +X): within 1 m of the tile origin; x only (+-0.5 m) on
        # the centred strips over a pit; +-0.5 m in x and y inside the 2.4 m cliff channels.
        self.events.reset_base.func = mdp.reset_root_state_per_terrain
        centerline = {"x": (-0.5, 0.5), "y": (0.0, 0.0)}
        channel = {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}
        self.events.reset_base.params = {
            "pose_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0), "yaw": (0.0, 0.0)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
            "terrain_pose_ranges": {
                "gap": centerline,
                "continuous_gap": centerline,
                "bream": centerline,
                "stepping_one_bridge": centerline,
                "stairs_cliff": channel,
            },
        }
        # Torso centre-of-mass offset U(-0.1, 0.1) m per axis, once at startup.
        self.events.base_com.params["asset_cfg"].body_names = "torso_link"
        self.events.base_com.params["com_range"] = {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (-0.1, 0.1)}
        # PD gains (Kp, Kd each x U(0.9, 1.1)) and motor strength (x U(0.8, 1.2)) per joint, resampled every reset.
        self.events.randomize_pd_gains_and_motor_strength = EventTerm(
            func=mdp.randomize_pd_gains_and_motor_strength,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINT_NAMES),
                "gain_scale_range": (0.9, 1.1),
                "strength_range": (0.8, 1.2),
            },
        )
        # Depth camera mounting-pose randomization (+-1 cm, +-5 deg pitch/yaw), as in Go2 HIM.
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

        # Align existing active reward weights with TienKung-Lab.
        self.rewards.undesired_contacts = None
        self.rewards.flat_orientation_l2.weight = -1.0
        self.rewards.dof_torques_l2.weight = 0.0
        self.rewards.action_rate_l2.weight = -0.01
        self.rewards.dof_acc_l2.weight = -2.5e-7

        # Commands, holding heading 0 (world +X); the yaw rate comes from the heading error. Robots on stair columns
        # (STAIR_TERRAINS) only walk forward: x in [0, 1.5] m/s, no lateral command, never standing.
        base = self.commands.base_velocity
        self.commands.base_velocity = mdp.TerrainAwareVelocityCommandCfg(
            asset_name=base.asset_name,
            resampling_time_range=base.resampling_time_range,
            rel_standing_envs=base.rel_standing_envs,
            rel_heading_envs=1.0,
            heading_command=True,
            heading_control_stiffness=base.heading_control_stiffness,
            debug_vis=base.debug_vis,
            ranges=mdp.TerrainAwareVelocityCommandCfg.Ranges(
                lin_vel_x=(-0.5, 2.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0), heading=(0.0, 0.0)
            ),
            terrain_names=list(STAIR_TERRAINS),
            terrain_ranges=mdp.TerrainAwareVelocityCommandCfg.TerrainRanges(
                lin_vel_x=(0.0, 1.5), lin_vel_y=(0.0, 0.0), ang_vel_z=(-1.0, 1.0), heading=(0.0, 0.0)
            ),
        )

        # Terminations: 20 s timeout and torso contact (1 N) are inherited; as in Go2 HIM, add the WMP fall rule
        # (z velocity below -3 m/s or upside down). Command-speed violation termination is disabled.
        self.terminations.base_contact.params["sensor_cfg"].body_names = ".*torso_link"
        self.terminations.fallen = DoneTerm(func=mdp.wmp_amp_fall)
        self.terminations.vel_violate = None
        # Root (pelvis) roll or pitch beyond +-45 deg, on every terrain level.
        self.terminations.base_tilt = DoneTerm(
            func=mdp.base_tilt, params={"max_roll_deg": 45.0, "max_pitch_deg": 45.0}
        )


@configclass
class H2HIMRoughEnvCfg_PLAY(H2HIMRoughEnvCfg):
    """Reduced-scale play configuration with observation noise disabled."""

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.episode_length_s = 20.0
        # spawn the robot randomly in the grid (instead of their terrain levels)
        self.scene.terrain.max_init_terrain_level = None
        # fewer levels to save memory; keep the curriculum column layout, which the per-terrain spawn relies on
        self.scene.terrain.terrain_generator = wmp_go1_terrain_cfg(num_rows=5)
        self.curriculum.terrain_levels = None

        self.commands.base_velocity.ranges.lin_vel_x = (0.5, 1.0)

        # disable observation noise for play (deterministic policy view)
        self.observations.policy.one_step_obs.params["add_noise"] = False
        self.observations.depth.depth_image.params["add_noise"] = False

        # remove disturbance events
        self.events.base_external_force_torque = None
        self.events.push_robot = None



##
# H1 rough terrain variant
##

H1_TERRAIN_AMP_CLASSES = {
    "pyramid_stairs": "walk_forward",  # robot starts on the top platform and walks down: no stair-descent clip
    "pyramid_stairs_inv": "stair_up",  # robot starts in the pit and climbs out
    "boxes": "walk_forward",
    "random_rough": "walk_forward",
    "hf_pyramid_slope": "walk_forward",
    "hf_pyramid_slope_inv": "walk_forward",
}
"""AMP motion class of each sub-terrain of Isaac Lab's ``ROUGH_TERRAINS_CFG`` (no gaps: only the two classes of
:data:`H1_TERRAIN_MOTION_CLASSES`)."""


def _use_h1_terrain(cfg: H2HIMRoughEnvCfg, num_rows: int = 10, num_cols: int = 20, curriculum: bool = True):
    """Swap the wmp_go1 terrain for the H1 rough terrain (Isaac Lab's ``ROUGH_TERRAINS_CFG``).

    The per-terrain spawn offsets of the wmp_go1 strips and channels do not apply: every robot spawns within
    ``pose_range`` (+-1 m, facing +X). The AMP discriminator uses the two-class one-hot of
    :data:`H1_TERRAIN_MOTION_CLASSES` (the runner loads only those clips). The forward-only stair commands apply to
    the two pyramid-stair sub-terrains.
    """
    cfg.scene.terrain.terrain_generator = ROUGH_TERRAINS_CFG.replace(
        num_rows=num_rows, num_cols=num_cols, curriculum=curriculum
    )
    cfg.events.reset_base.params["terrain_pose_ranges"] = {}
    cfg.amp_terrain_classes = H1_TERRAIN_AMP_CLASSES
    cfg.amp_motion_classes = H1_TERRAIN_MOTION_CLASSES
    cfg.commands.base_velocity.terrain_names = ["pyramid_stairs", "pyramid_stairs_inv"]


@configclass
class H2HIMRoughH1TerrainEnvCfg(H2HIMRoughEnvCfg):
    """:class:`H2HIMRoughEnvCfg` on the H1 rough terrain: pyramid stairs (0.05-0.23 m steps) up and down, random boxes,
    random rough ground and pyramid slopes up and down, 10 levels x 20 columns of 8 x 8 m tiles.

    Everything else (robot, observations incl. depth, AMP, rewards, terminations, commands) is unchanged.
    """

    def __post_init__(self):
        super().__post_init__()
        _use_h1_terrain(self)


@configclass
class H2HIMRoughH1TerrainEnvCfg_PLAY(H2HIMRoughEnvCfg_PLAY):
    """Play configuration of :class:`H2HIMRoughH1TerrainEnvCfg`: a random 5 x 5 grid, as the H1 play configuration."""

    def __post_init__(self):
        super().__post_init__()
        _use_h1_terrain(self, num_rows=5, num_cols=5, curriculum=False)

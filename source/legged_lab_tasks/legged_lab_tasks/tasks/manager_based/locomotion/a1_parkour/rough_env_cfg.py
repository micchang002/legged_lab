# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree A1 vision + proprioception HIM environment on the WMP ``a1_amp`` parkour terrains (RENet-style).

On top of the standard Isaac Lab A1 rough-terrain setup this config adds:

- **Robot**: :obj:`UNITREE_A1_CFG` with WMP ``a1_amp``'s motors: explicit PD control with Kp 40, Kd 1, and torques
  clipped at the WMP A1 URDF limits (hip 20 Nm, thigh / calf 30 Nm), without a torque-speed curve.
- **Commands** (WMP ``a1_amp``): forward speeds in ``[0.0, 0.8]``, below 0.2 m/s set to 0 (stand); a yaw rate that
  steers back to world +X, the direction of every WMP course, except on rough flat ground, where a sampled yaw rate is
  held for 10 s; tracking uses the WMP ``a1_amp`` clipped exponential reward.
- **Terrains**: the WMP ``a1_amp`` terrain curriculum (see :mod:`legged_lab_tasks.terrains`) with WMP's 20 columns
  (:data:`A1_TERRAIN_COLUMNS`), and WMP's spawn rule (no y offset on gap and tilt tiles). The gaps widen from 0.05 m
  to 0.8 m over the levels (:data:`A1_GAP_RANGE`) instead of WMP's 1.0 m at full difficulty.
- **Terminations**: WMP ``a1_amp``'s trunk contact, fall and velocity-violation rules.
- **Rewards**: WMP ``a1_amp``'s terms and scales (see :class:`A1ParkourRewardsCfg`), with the summed task reward
  clipped at zero (WMP ``only_positive_rewards``).
- **AMP**: the training algorithm adds a learned motion-style reward from WMP's A1 mocap clips (configured in
  ``agents/rsl_rl_him_cfg.py``). The clips are stored in FL, FR, RL, RR leg order (Isaac Gym order), so AMP states
  are read in it. The Gym environment (:class:`~legged_lab_tasks.amp.AMPEnv`) captures terminal motion states before
  reset.
- **RealSense D435 depth camera**: a ray-caster camera at WMP ``a1_amp``'s front camera position on the trunk (10 Hz,
  2 m range) with RENet's randomization (distance + Gaussian noise, mounting-pose perturbation, edge crop + resize to
  48x64, last 2 frames).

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

from isaaclab_tasks.manager_based.locomotion.velocity.config.a1.rough_env_cfg import UnitreeA1RoughEnvCfg
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import MySceneCfg

from isaaclab_assets.robots.unitree import UNITREE_A1_CFG  # isort: skip

from legged_lab_tasks import mdp
from legged_lab_tasks.assets import NoisyIdealPDActuatorCfg
from legged_lab_tasks.terrains import wmp_terrain_cfg

A1_TERRAIN_COLUMNS = {
    "slope": 1,
    "stairs_up": 3,
    "stairs_down": 3,
    "gap": 5,
    "pit": 6,
    "tilt": 1,
    "crawl": 0,
    "rough_flat": 1,
}
"""Columns per WMP terrain kind: WMP ``a1_amp``'s 20 columns (its ``terrain_proportions`` x ``num_cols = 20``)."""

A1_NUM_TERRAIN_COLS = sum(A1_TERRAIN_COLUMNS.values())

A1_GAP_RANGE = (0.05, 0.8)
"""Gap width (m) at the first and the last level, linear in between and exact (WMP: 0 to 1.0 m, in 0.1 m cells)."""

A1_MOTION_JOINTS = [f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR") for joint in ("hip", "thigh", "calf")]
"""Joint order of WMP's A1 reference clips."""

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

DEPTH_CAMERA_POS = (0.27, 0.0, 0.03)
"""Nominal camera position in the A1 ``trunk`` frame (m), from WMP ``a1_amp``. Match this to the real mount."""

DEPTH_CAMERA_PITCH_DEG = 0.0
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
class A1ParkourSceneCfg(MySceneCfg):
    """Locomotion scene with a trunk-mounted RealSense-like ray-caster depth camera."""

    depth_camera = RayCasterCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/trunk",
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
class A1ParkourObservationsCfg:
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
class A1ParkourRewardsCfg:
    """WMP ``a1_amp`` reward set (``legged_gym/envs/a1/a1_amp_config.py``): the same terms and scales.

    Both legged_gym and the Isaac Lab reward manager multiply each weight by ``step_dt``, so the WMP scales are used
    directly. The A1-only terms at the end (not in WMP) are disabled.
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
    # WMP: penalize_contacts_on = ["thigh", "calf"] at > 0.1 N; trunk contact terminates instead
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
    # A1 only (not in WMP): second difference of the actions, DreamWaQ's smoothness term and weight
    action_smoothness = RewTerm(func=mdp.ActionSmoothness, weight=-0.01)
    # WMP dof_error: L2 deviation of all joints from the default pose
    dof_error_l2 = RewTerm(func=mdp.joint_deviation_l2, weight=-0.04)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)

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
            "min_level": 1,
            # edge band (WMP): the cell below each step > 0.75 * 0.1 m, widened by 1 cell on each side along x;
            # edge_side="high", dilation=0 keeps only the walkable top cell of every lip, `resolution` wide
            "slope_threshold": 0.75,
            "resolution": 0.05,  # mask cell size (m); None: the terrain's 0.1 m grid
            "edge_side": "low",
            "dilation": 1,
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
    cheat = RewTerm(func=mdp.cheat, weight=-10.0, params={"exclude_terrain_names": ("rough_flat",)})

    # -- A1 only (not in WMP), disabled to match WMP
    # plain-penalty stand-in for RENet's NP3O joint-limit constraint (WMP has no joint-limit penalty)
    # dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-1.0)
    # metres the feet sink below the platform rim into a gap, summed over feet and capped at 0.3 m each
    feet_below_gap = RewTerm(
        func=mdp.FeetBelowGap,
        weight=-10.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "terrain_names": ("gap",),
            "foot_radius": 0.02,  # A1 foot sphere
        },
    )
    # while the trunk is within 0.3 m (along x) of a height change over 0.3 m on a high-platform (pit) or gap tile,
    # penalize FL-FR and RL-RR thigh/calf angle differences, so the legs of each pair move together (hop)
    # obstacle_bound_gait = RewTerm(
    #     func=mdp.ObstacleBoundGait,
    #     weight=-10.0,
    #     params={"terrain_names": ("pit", "gap"), "zone_radius": 0.3, "height_diff": 0.3},
    # )


@configclass
class A1ParkourEnvCfg(UnitreeA1RoughEnvCfg):
    """A1 parkour-terrain velocity tracking with HIM + depth observations and WMP A1 AMP."""

    scene: A1ParkourSceneCfg = A1ParkourSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: A1ParkourObservationsCfg = A1ParkourObservationsCfg()

    only_positive_rewards: bool = True
    """Clip the summed task reward of each step at zero (WMP ``only_positive_rewards``), see
    :class:`~legged_lab_tasks.amp.AMPEnv`."""

    amp_motion_joints: list[str] = A1_MOTION_JOINTS
    """Joint order of the AMP reference clips; the environment reads AMP states in this order."""

    def __post_init__(self):
        # Reuse the standard A1 rough setup (robot, events, height scanner @ trunk).
        super().__post_init__()

        # WMP a1_amp motors: PD torque clipped at the URDF effort limits (legged_gym _compute_torques), no torque-speed
        # curve.
        self.scene.robot = UNITREE_A1_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot",
            # WMP a1_amp spawn height above the tile origin (Isaac Lab's A1 default is 0.42 m)
            init_state=UNITREE_A1_CFG.init_state.replace(pos=(0.0, 0.0, 0.35)),
            actuators={
                "hips": NoisyIdealPDActuatorCfg(
                    joint_names_expr=[".*_hip_joint"],
                    effort_limit=20.0,
                    velocity_limit=52.4,
                    stiffness=40.0,
                    damping=1.0,
                    friction=0.0,
                    strength_range=(0.8, 1.2),  # WMP randomize_motor_strength, every physics step
                ),
                "thighs_calves": NoisyIdealPDActuatorCfg(
                    joint_names_expr=[".*_thigh_joint", ".*_calf_joint"],
                    effort_limit=30.0,
                    velocity_limit=28.6,
                    stiffness=40.0,
                    damping=1.0,
                    friction=0.0,
                    strength_range=(0.8, 1.2),
                ),
            },
        )

        # WMP action latency: each policy step, the first 0 or 1 physics step (0-5 ms) keeps the previous targets.
        self.actions.joint_pos = mdp.DelayedJointPositionActionCfg(
            asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True, latency_substeps=(0, 1)
        )

        # WMP a1_amp terrain: 10 levels x 20 columns of 8 x 8 m tiles, start at level zero; A1 gap widths.
        self.scene.terrain.terrain_generator = wmp_terrain_cfg(
            num_cols=A1_NUM_TERRAIN_COLS, proportions=A1_TERRAIN_COLUMNS, gap_range=A1_GAP_RANGE
        )
        self.scene.terrain.max_init_terrain_level = 0
        # Stairs, pit blocks and tilt/crawl boxes create more contact patches than the base 10 * 2**15 buffer.
        self.sim.physx.gpu_max_rigid_patch_count = 2**20

        # WMP a1_amp commands, resampled every 10 s. Every WMP course runs along world +X: the yaw rate steers back to
        # heading 0 (clip(0.5 * heading error, -1, 1)) on all terrains except rough_flat, where a yaw rate sampled from
        # ang_vel_z is held for the interval, so the policy learns commanded turning there. Forward speeds below
        # 0.2 m/s are set to 0 (about a quarter of the robots stand). On the gap and pit (high-platform) tracks, the
        # forward speed is sampled from 0.3-1.0 m/s instead: those envs always move, fast enough to jump.
        self.commands.base_velocity = mdp.TerrainAwareVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(10.0, 10.0),
            rel_standing_envs=0.0,
            rel_heading_envs=1.0,
            heading_command=True,
            heading_control_stiffness=0.5,
            debug_vis=True,
            ranges=mdp.TerrainAwareVelocityCommandCfg.Ranges(
                lin_vel_x=(0.0, 0.8), lin_vel_y=(0.0, 0.0), ang_vel_z=(-1.0, 1.0), heading=(0.0, 0.0)
            ),
            terrain_names=["gap", "pit"],
            terrain_ranges=mdp.TerrainAwareVelocityCommandCfg.TerrainRanges(
                lin_vel_x=(0.3, 1.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(-1.0, 1.0), heading=(0.0, 0.0)
            ),
            free_yaw_terrain_names=["rough_flat"],
            min_lin_vel_norm=0.2,
        )

        # -- rewards
        self.rewards = A1ParkourRewardsCfg()

        # -- events: WMP spawn, within 1 m of the tile origin (x only on gap/tilt tiles), facing world +X
        self.events.reset_base.func = mdp.reset_root_state_wmp
        self.events.reset_base.params["pose_range"] = {"x": (-1.0, 1.0), "y": (-1.0, 1.0), "yaw": (0.0, 0.0)}
        self.events.reset_base.params["centerline_terrain_names"] = ("gap", "tilt")
        # WMP reset: random base velocity (all 6 components) and joints at U(0.5, 1.5) x default
        self.events.reset_base.params["velocity_range"] = {
            key: (-0.5, 0.5) for key in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        self.events.reset_robot_joints.params["position_range"] = (0.5, 1.5)
        self.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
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
        # -- events: WMP a1_amp domain randomization
        # one friction coefficient per robot (static = dynamic, all shapes), no restitution
        self.events.physics_material = EventTerm(
            func=mdp.randomize_friction_coefficient,
            mode="startup",
            params={"friction_range": (0.5, 2.0), "restitution_range": (0.0, 0.0)},
        )
        # trunk mass + U(0, 3) kg, other links x U(0.8, 1.2), trunk CoM +-5 cm
        self.events.add_base_mass.params["mass_distribution_params"] = (0.0, 3.0)
        self.events.randomize_link_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=[".*_hip", ".*_thigh", ".*_calf", ".*_foot"]),
                "mass_distribution_params": (0.8, 1.2),
                "operation": "scale",
            },
        )
        self.events.base_com = EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="trunk"),
                "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
            },
        )
        # PD gains Kp, Kd x U(0.8, 1.2) per joint, resampled at every reset
        self.events.randomize_pd_gains = EventTerm(
            func=mdp.randomize_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "stiffness_distribution_params": (0.8, 1.2),
                "damping_distribution_params": (0.8, 1.2),
                "operation": "scale",
            },
        )
        # every 15 s, all robots at once: base x / y velocity set to U(-1, 1) m/s
        self.events.push_robot = EventTerm(
            func=mdp.push_by_setting_xy_velocity,
            mode="interval",
            interval_range_s=(15.0, 15.0),
            is_global_time=True,
            params={"velocity_range": (-1.0, 1.0)},
        )

        # WMP a1_amp terminations: 20 s timeout and trunk contact (1 N, from the A1 rough setup) are inherited; add
        # its fall rule and the velocity violation. No sideways termination: WMP a1_amp has none.
        self.terminations.fallen = DoneTerm(func=mdp.wmp_amp_fall)
        self.terminations.vel_violate = DoneTerm(
            func=mdp.wmp_amp_vel_violate, params={"command_name": "base_velocity", "max_error": 1.5, "min_level": 3}
        )


@configclass
class A1ParkourEnvCfg_PLAY(A1ParkourEnvCfg):
    """Reduced-scale play configuration with observation noise disabled."""

    def __post_init__(self):
        super().__post_init__()

        # Smaller scene for play.
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        self.scene.terrain.terrain_generator = wmp_terrain_cfg(
            num_rows=5, num_cols=A1_NUM_TERRAIN_COLS, proportions=A1_TERRAIN_COLUMNS, gap_range=A1_GAP_RANGE
        )
        self.curriculum.terrain_levels = None

        # Disable observation noise for play (deterministic policy view).
        self.observations.policy.one_step_obs.params["add_noise"] = False
        self.observations.depth.depth_image.params["add_noise"] = False

        # Remove disturbance events.
        self.events.base_external_force_torque = None
        self.events.push_robot = None


##
# GRU variant: Extreme Parkour's recurrent depth encoder (legged_lab_tasks.rl.HIMDepthGRUActor)
##


@configclass
class A1ParkourGRUObservationsCfg(A1ParkourObservationsCfg):
    """Observations of the GRU variant: the baseline's, plus the new-depth-frame flag the actor's GRU steps on."""

    @configclass
    class DepthUpdatedCfg(ObsGroup):
        """1 at the steps with a new depth frame, else 0; shape ``(1,)``."""

        depth_updated = ObsTerm(func=mdp.DepthFrameUpdated, params={"sensor_cfg": SceneEntityCfg("depth_camera")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    depth_updated: DepthUpdatedCfg = DepthUpdatedCfg()


def _use_gru_observations(env_cfg: A1ParkourEnvCfg):
    # As in Extreme Parkour, one depth frame: the memory is in the GRU.
    env_cfg.observations.depth.depth_image.params["num_frames"] = 1


@configclass
class A1ParkourGRUEnvCfg(A1ParkourEnvCfg):
    """:class:`A1ParkourEnvCfg` for the GRU variant: one depth frame and the new-frame flag."""

    observations: A1ParkourGRUObservationsCfg = A1ParkourGRUObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        _use_gru_observations(self)


@configclass
class A1ParkourGRUEnvCfg_PLAY(A1ParkourEnvCfg_PLAY):
    """:class:`A1ParkourEnvCfg_PLAY` for the GRU variant."""

    observations: A1ParkourGRUObservationsCfg = A1ParkourGRUObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        _use_gru_observations(self)

# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree H2 whole-body motion tracking on flat ground, with the H2 HIM actor and an AMP style reward.

- **Reference**: one soma-retargeter clip (``flash_step``), converted to a control-rate ``.npz`` with world body poses
  by ``scripts/tools/h2_csv_to_npz.py``. :class:`~.mdp.MotionCommand` plays it from a random frame per episode
  (reference state initialization); the episode ends at the last frame.
- **Actor (proprioception only)**: the HIM history of the 69-d one-step proprioception (IMU angular velocity and
  gravity, 21 joint positions / velocities, last action) and, straight to the policy MLP, the reference command:
  reference joint positions / velocities and the reference torso orientation relative to the robot's torso.
- **Critic**: true base velocity (the HIM estimator target), the clean one-step observation, the reference command and
  the privileged anchor / body poses.
- **Rewards**: BeyondMimic tracking kernels (global anchor, relative body pose, body velocities) plus joint-position
  and foot-contact matching, with light regularization. The AMP style reward over the same 21 joints is added by
  :class:`~legged_lab_tasks.rl.ConditionalAMPHIMPPO` with a single motion class (the tracked clip). It reads the raw
  CSV: its features (joint angles, root-frame velocities) do not depend on the canonicalization or the ground offset
  of the tracking reference.

The policy controls 21 joints (legs, waist, shoulder pitch/roll, elbow); head, shoulder yaw and wrists are locked at 0.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from legged_lab_tasks.data import DATA_DIR

from . import mdp

from legged_lab_tasks.assets import H2_CFG  # isort: skip

##
# Joint sets and reference clips
##

TRACK_ACTION_JOINTS = [
    *(f"{side}_{joint}_joint" for side in ("left", "right") for joint in (
        "hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll",
    )),
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    *(f"{side}_{joint}_joint" for side in ("left", "right") for joint in ("shoulder_pitch", "shoulder_roll", "elbow")),
]
"""The 21 joints the policy controls, in action / observation / AMP order."""

TRACK_LOCKED_JOINTS = ["head_.*_joint", ".*_shoulder_yaw_joint", ".*_wrist_.*_joint"]
"""Joints locked at 0 (regex), in the environment and in the tracking reference."""

TRACK_MOTION_DIR = str(DATA_DIR / "motions" / "h2_retarget")
TRACK_MOTION_NAME = "flash_step"
TRACK_MOTION_NPZ = f"{TRACK_MOTION_DIR}/{TRACK_MOTION_NAME}.npz"
"""Tracking reference made from the CSV by ``scripts/tools/h2_csv_to_npz.py``."""

TRACK_MOTION_FILES = {TRACK_MOTION_NAME: [f"{TRACK_MOTION_DIR}/{TRACK_MOTION_NAME}.csv"]}
"""AMP reference clips (one class)."""

TRACK_CSV_FPS = 30.0
"""Frame rate of the soma-retargeter CSVs (that of the source BVH)."""


def clip_files(name: str) -> tuple[str, dict[str, list[str]]]:
    """Tracking reference (``.npz``) and AMP clips (one class, named after the clip) of the clip ``name``.

    The ``.npz`` is made from ``<name>.csv`` by ``scripts/tools/h2_csv_to_npz.py``.
    """
    return f"{TRACK_MOTION_DIR}/{name}.npz", {name: [f"{TRACK_MOTION_DIR}/{name}.csv"]}


def clip_duration(name: str) -> float:
    """Clip length [s], from the number of CSV frames."""
    with open(f"{TRACK_MOTION_DIR}/{name}.csv") as f:
        frames = sum(1 for _ in f) - 1
    return (frames - 1) / TRACK_CSV_FPS


NUM_ONE_STEP_OBS = 6 + 3 * len(TRACK_ACTION_JOINTS)
"""One-step proprioception: 3 + 3 + 21 + 21 + 21 = 69."""

HISTORY_LENGTH = 10
"""One-step observations stacked for the HIM actor."""

ANCHOR_BODY = "torso_link"
FOOT_BODIES = ["left_ankle_pitch_link", "right_ankle_pitch_link"]
HAND_BODIES = ["left_wrist_yaw_link", "right_wrist_yaw_link"]
TRACKED_BODIES = [
    "pelvis",
    "torso_link",
    *(f"{side}_{link}_link" for side in ("left", "right") for link in ("hip_roll", "knee", "ankle_pitch")),
    *(f"{side}_{link}_link" for side in ("left", "right") for link in ("shoulder_roll", "elbow", "wrist_yaw")),
]
"""Tracked bodies (14). The wrists are locked, so the wrist-yaw links stand for the hands."""


##
# Scene
##


@configclass
class H2TrackSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
    )
    robot: ArticulationCfg = H2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


##
# MDP
##


@configclass
class CommandsCfg:
    motion = mdp.MotionCommandCfg(
        asset_name="robot",
        motion_file=TRACK_MOTION_NPZ,
        joint_names=TRACK_ACTION_JOINTS,
        body_names=TRACKED_BODIES,
        anchor_body_name=ANCHOR_BODY,
        resampling_time_range=(1.0e9, 1.0e9),
        random_start=True,
        pose_range={"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.01, 0.01), "roll": (-0.1, 0.1),
                    "pitch": (-0.1, 0.1), "yaw": (-0.2, 0.2)},
        velocity_range={"x": (-0.2, 0.2), "y": (-0.2, 0.2), "z": (-0.1, 0.1), "roll": (-0.2, 0.2),
                        "pitch": (-0.2, 0.2), "yaw": (-0.3, 0.3)},
        joint_position_range=(-0.1, 0.1),
        debug_vis=False,
    )


@configclass
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=TRACK_ACTION_JOINTS, scale=0.25, use_default_offset=True, preserve_order=True
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """HIM history (first actor group): the one-step proprioception, stacked ``HISTORY_LENGTH`` times."""

        one_step_obs = ObsTerm(
            func=mdp.proprio_one_step_obs,
            params={"add_noise": True, "joint_asset_cfg": SceneEntityCfg("robot", joint_names=TRACK_ACTION_JOINTS,
                                                                          preserve_order=True)},
        )

        def __post_init__(self):
            # Noise is applied inside `proprio_one_step_obs`, per component.
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = HISTORY_LENGTH
            self.flatten_history_dim = True

    @configclass
    class MotionCfg(ObsGroup):
        """Reference command, fed to the policy MLP directly (42 + 6)."""

        command = ObsTerm(func=mdp.motion_command, params={"command_name": "motion"})
        anchor_ori_b = ObsTerm(
            func=mdp.motion_anchor_ori_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.05, n_max=0.05)
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """``[base_lin_vel(3), one_step_obs(69)]`` first (the HIM estimator target), then privileged tracking state."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        one_step_obs = ObsTerm(
            func=mdp.proprio_one_step_obs,
            params={"add_noise": False, "joint_asset_cfg": SceneEntityCfg("robot", joint_names=TRACK_ACTION_JOINTS,
                                                                           preserve_order=True)},
        )
        command = ObsTerm(func=mdp.motion_command, params={"command_name": "motion"})
        anchor_pos_b = ObsTerm(func=mdp.motion_anchor_pos_b, params={"command_name": "motion"})
        anchor_ori_b = ObsTerm(func=mdp.motion_anchor_ori_b, params={"command_name": "motion"})
        body_pos_b = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": "motion"})
        body_ori_b = ObsTerm(func=mdp.robot_body_ori_b, params={"command_name": "motion"})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    motion: MotionCfg = MotionCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    # startup
    lock_unused_joints = EventTerm(
        func=mdp.lock_joints,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=TRACK_LOCKED_JOINTS)},
    )
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.6, 1.2),
            "dynamic_friction_range": (0.5, 0.9),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    torso_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )
    # reset (the robot state itself is set by the motion command: reference state initialization)
    randomize_pd_gains_and_motor_strength = EventTerm(
        func=mdp.randomize_pd_gains_and_motor_strength,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=TRACK_ACTION_JOINTS),
            "gain_scale_range": (0.9, 1.1),
            "strength_range": (0.9, 1.1),
        },
    )
    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(3.0, 6.0),
        params={"velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}},
    )


@configclass
class RewardsCfg:
    """Tracking kernels (positive) plus light regularization."""

    motion_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp, weight=0.5, params={"command_name": "motion", "std": 0.3}
    )
    motion_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp, weight=0.5, params={"command_name": "motion", "std": 0.4}
    )
    motion_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp, weight=1.0, params={"command_name": "motion", "std": 0.3}
    )
    motion_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp, weight=1.0, params={"command_name": "motion", "std": 0.4}
    )
    motion_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp, weight=1.0, params={"command_name": "motion", "std": 1.0}
    )
    motion_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 3.14},
    )
    motion_joint_pos = RewTerm(
        func=mdp.motion_joint_position_error_exp, weight=0.5, params={"command_name": "motion", "std": 0.3}
    )
    feet_contact_match = RewTerm(
        func=mdp.motion_feet_contact_match,
        weight=0.3,
        params={
            "command_name": "motion",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODIES, preserve_order=True),
            "foot_body_names": FOOT_BODIES,
        },
    )

    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.1)
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=TRACK_ACTION_JOINTS)},
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.1,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=r"^(?!left_ankle_pitch_link$)(?!right_ankle_pitch_link$)"
                r"(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$).+$"
            ),
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.2,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODIES),
            "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_BODIES),
        },
    )
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-50.0)


@configclass
class TerminationsCfg:
    motion_end = DoneTerm(func=mdp.motion_end, params={"command_name": "motion"}, time_out=True)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    anchor_pos = DoneTerm(func=mdp.bad_anchor_pos_z, params={"command_name": "motion", "threshold": 0.25})
    anchor_ori = DoneTerm(func=mdp.bad_anchor_ori, params={"command_name": "motion", "threshold": 0.8})
    ee_body_pos = DoneTerm(
        func=mdp.bad_body_pos_z,
        params={"command_name": "motion", "threshold": 0.25, "body_names": FOOT_BODIES + HAND_BODIES},
    )
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="torso_link"), "threshold": 1.0},
    )


##
# Environment
##


@configclass
class H2TrackFlatEnvCfg(ManagerBasedRLEnvCfg):
    """H2 tracking of ``flash_step`` on flat ground."""

    scene: H2TrackSceneCfg = H2TrackSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    amp_motion_joints: list[str] = TRACK_ACTION_JOINTS
    """Joint order of the AMP features (read by :class:`~legged_lab_tasks.amp.AMPEnv`)."""

    amp_motion_classes: list[str] = [TRACK_MOTION_NAME]
    """Single AMP motion class; the runner's ``amp_cfg.motion_files`` gives its clip."""

    amp_terrain_classes: dict[str, str] = {}

    amp_default_class: str = TRACK_MOTION_NAME

    only_positive_rewards: bool = False
    """Keep penalties effective (the tracking kernels are positive)."""

    def __post_init__(self):
        self.decimation = 4
        # Longer than the clip: the episode ends at its last frame (``motion_end``).
        self.episode_length_s = 10.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.scene.contact_forces.update_period = self.sim.dt
        self.viewer.eye = (3.0, 3.0, 2.0)
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"


@configclass
class H2TrackFlatEnvCfg_PLAY(H2TrackFlatEnvCfg):
    """Play the whole clip from frame 0, without noise or pushes, with the reference shown as spheres."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.commands.motion.random_start = False
        self.commands.motion.pose_range = {}
        self.commands.motion.velocity_range = {}
        self.commands.motion.joint_position_range = (0.0, 0.0)
        self.commands.motion.debug_vis = True
        self.observations.policy.one_step_obs.params["add_noise"] = False
        self.observations.motion.enable_corruption = False
        self.events.push_robot = None


##
# Other clips: the same task with another reference
##


def use_clip(cfg: H2TrackFlatEnvCfg, name: str):
    """Track the soma-retargeter clip ``name`` (``<name>.csv`` / ``<name>.npz`` in the retarget output folder)."""
    cfg.commands.motion.motion_file = clip_files(name)[0]
    cfg.amp_motion_classes = [name]
    cfg.amp_default_class = name
    # The episode must outlast the clip, which ends it (``motion_end``) from any start frame.
    cfg.episode_length_s = max(cfg.episode_length_s, clip_duration(name) + 1.0)


@configclass
class H2TrackFlashStepDanceEnvCfg(H2TrackFlatEnvCfg):
    """H2 tracking of ``flash_step_dance``."""

    def __post_init__(self):
        super().__post_init__()
        use_clip(self, "flash_step_dance")


@configclass
class H2TrackFlashStepDanceEnvCfg_PLAY(H2TrackFlatEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        use_clip(self, "flash_step_dance")


@configclass
class H2TrackScreencast1038EnvCfg(H2TrackFlatEnvCfg):
    """H2 tracking of ``screencast_1038``."""

    def __post_init__(self):
        super().__post_init__()
        use_clip(self, "screencast_1038")


@configclass
class H2TrackScreencast1038EnvCfg_PLAY(H2TrackFlatEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        use_clip(self, "screencast_1038")

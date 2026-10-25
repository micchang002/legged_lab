# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for robots that are not shipped with Isaac Lab.

The following configurations are available:

* :obj:`H2_CFG`: H2 humanoid robot (31-DOF)
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

##
# Configuration
##

# Local path to the H2 humanoid asset (custom robot, not on the Nucleus server).
# Move the asset into the project's assets tree and update this path if you relocate it.
H2_USD_PATH = "/home/micchang002/Downloads/H2/H2.usd"

H2_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=H2_USD_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # Resting pelvis height for the bent-knee default pose on flat ground (measured ~0.94 m with the tuned gains).
        pos=(0.0, 0.0, 1.0),
        joint_pos={
            ".*_hip_yaw_joint": 0.0,
            ".*_hip_roll_joint": 0.0,
            ".*_hip_pitch_joint": -0.20,
            ".*_knee_joint": 0.42,
            ".*_ankle_pitch_joint": -0.23,
            ".*_ankle_roll_joint": 0.0,
            "waist_.*_joint": 0.0,
            "head_.*_joint": 0.0,
            "left_shoulder_roll_joint": 0.16,
            "left_shoulder_pitch_joint": 0.35,
            "right_shoulder_roll_joint": -0.16,
            "right_shoulder_pitch_joint": 0.35,
            ".*_elbow_joint": 0.87,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        # Legs + waist. Gains from the H2 deployment PD table (legs kp 200/180/180/200, kd 5; waist kp 100, kd 8 on
        # all 3 waist joints); armature added for solver stability.
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_yaw_joint",
                ".*_hip_roll_joint",
                ".*_hip_pitch_joint",
                ".*_knee_joint",
                "waist_.*_joint",
            ],
            effort_limit_sim=360,
            stiffness={
                ".*_hip_pitch_joint": 200.0,
                ".*_hip_roll_joint": 180.0,
                ".*_hip_yaw_joint": 180.0,
                ".*_knee_joint": 200.0,
                "waist_.*_joint": 100.0,
            },
            damping={
                ".*_hip_pitch_joint": 5.0,
                ".*_hip_roll_joint": 5.0,
                ".*_hip_yaw_joint": 5.0,
                ".*_knee_joint": 5.0,
                "waist_.*_joint": 8.0,
            },
            armature=0.02,
        ),
        # Ankles (roll + pitch), from the H2 deployment PD table; armature added for solver stability.
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            effort_limit_sim=200,
            stiffness={".*_ankle_roll_joint": 10.0, ".*_ankle_pitch_joint": 20.0},
            damping={".*_ankle_roll_joint": 2.0, ".*_ankle_pitch_joint": 2.0},
            armature=0.02,
        ),
        # Shoulders, elbows and wrists, from the H2 deployment PD table.
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
                ".*_wrist_.*_joint",
            ],
            effort_limit_sim=120,
            stiffness={
                ".*_shoulder_pitch_joint": 60.0,
                ".*_shoulder_roll_joint": 20.0,
                ".*_shoulder_yaw_joint": 10.0,
                ".*_elbow_joint": 10.0,
                ".*_wrist_roll_joint": 20.0,
                ".*_wrist_pitch_joint": 8.0,
                ".*_wrist_yaw_joint": 8.0,
            },
            damping={
                ".*_shoulder_pitch_joint": 3.0,
                ".*_shoulder_roll_joint": 1.5,
                ".*_shoulder_yaw_joint": 1.0,
                ".*_elbow_joint": 1.0,
                ".*_wrist_.*_joint": 1.0,
            },
        ),
        # Head (no H1 analogue): light PD just to hold it near the default pose.
        "head": ImplicitActuatorCfg(
            joint_names_expr=["head_.*_joint"],
            effort_limit_sim=40,
            stiffness={"head_.*_joint": 40.0},
            damping={"head_.*_joint": 10.0},
        ),
    },
)
"""Configuration for the Unitree H2 Humanoid robot (31-DOF).

The H2 adds a 3-DOF waist, a 2-DOF head and 3-DOF wrists on top of the H1 leg/arm layout, and uses the
``*_joint`` / ``*_link`` naming convention with a ``pelvis`` root (unlike H1's bare joint names + ``torso`` root).
PD gains mirror :obj:`H1_CFG`: hips/knee/waist on the H1 leg gains, ankles on the H1 feet gains, and
shoulders/elbows/wrists on the H1 arm gains; the head gets a light PD group with no H1 equivalent.
"""


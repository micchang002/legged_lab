# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Replay an H2 soma-retargeter CSV motion on a fixed-base H2 to check it visually.

The pelvis is fixed in the air (gravity off) and the joints are set kinematically from the CSV every frame, matched by
joint name. By default, as in the H2 HIM training, only the 16 policy/AMP joints follow the CSV and the others (waist,
head, shoulder roll/yaw, wrists) are locked at 0. ``--all_joints`` replays every joint of the CSV instead.

.. code-block:: bash

    python scripts/demos/replay_h2_reference_motion.py
    python scripts/demos/replay_h2_reference_motion.py --all_joints --speed 0.5

"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Replay an H2 reference motion CSV on a fixed-base H2.")
parser.add_argument(
    "--csv", type=str, default="source/legged_lab_tasks/legged_lab_tasks/data/motions/h2_retarget/walk_forward.csv"
)
parser.add_argument("--fps", type=float, default=30.0, help="Frame rate of the CSV (that of the source BVH).")
parser.add_argument("--speed", type=float, default=1.0, help="Playback speed factor.")
parser.add_argument("--root_height", type=float, default=1.5, help="Height of the fixed pelvis [m].")
parser.add_argument("--all_joints", action="store_true", help="Replay all CSV joints instead of only the 16 AMP ones.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import csv
import time

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation

from legged_lab_tasks.assets import H2_CFG  # isort: skip
from legged_lab_tasks.tasks.manager_based.locomotion.h2_him.rough_env_cfg import AMP_MOTION_JOINTS  # isort: skip


def load_motion(path, joint_names, replay_names):
    """CSV joint angles [rad] in ``joint_names`` order; joints outside ``replay_names`` are 0 (locked)."""
    with open(path, newline="") as f:
        header = next(csv.reader(f))
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    missing = [name for name in joint_names if name not in header]
    if missing:
        print(f"[WARN] Robot joints not in CSV (kept at 0): {missing}")
    extra = [name for name in header[7:] if name not in joint_names]
    if extra:
        print(f"[WARN] CSV joints not on the robot (ignored): {extra}")
    frames = np.zeros((len(data), len(joint_names)), dtype=np.float32)
    for i, name in enumerate(joint_names):
        if name in header and name in replay_names:
            frames[:, i] = np.deg2rad(data[:, header.index(name)])
    return frames


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 60.0, device=args_cli.device))
    sim.set_camera_view([2.5, 2.5, args_cli.root_height + 0.5], [0.0, 0.0, args_cli.root_height - 0.3])

    sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2000.0).func("/World/light", sim_utils.DomeLightCfg(intensity=2000.0))

    robot_cfg = H2_CFG.replace(prim_path="/World/H2")
    robot_cfg.spawn.rigid_props.disable_gravity = True
    robot_cfg.spawn.articulation_props.fix_root_link = True
    robot_cfg.init_state.pos = (0.0, 0.0, args_cli.root_height)
    robot = Articulation(robot_cfg)

    sim.reset()

    joint_names = robot.joint_names
    replay_names = set(joint_names) if args_cli.all_joints else set(AMP_MOTION_JOINTS)
    frames = torch.tensor(load_motion(args_cli.csv, joint_names, replay_names), device=sim.device)
    limits = robot.data.soft_joint_pos_limits[0]
    out = ((frames < limits[:, 0]) | (frames > limits[:, 1])).any(0)
    if out.any():
        print(f"[WARN] Motion leaves the soft joint limits on: {[n for n, o in zip(joint_names, out.tolist()) if o]}")

    num_frames = len(frames)
    duration = (num_frames - 1) / args_cli.fps
    print(f"[INFO] {args_cli.csv}: {num_frames} frames, {duration:.2f} s at {args_cli.fps} fps")
    print(f"[INFO] Replaying {'all joints' if args_cli.all_joints else '16 AMP joints, others locked at 0'}")

    zero_vel = torch.zeros_like(frames[:1])
    t = 0.0
    while simulation_app.is_running():
        start = time.time()
        # Linearly interpolate the CSV at the playback time (looping).
        index = (t % duration) * args_cli.fps
        lo = min(int(index), num_frames - 2)
        q = torch.lerp(frames[lo], frames[lo + 1], index - lo).unsqueeze(0)
        robot.write_joint_state_to_sim(q, zero_vel)
        robot.set_joint_position_target(q)
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim.get_physics_dt())
        t += sim.get_physics_dt() * args_cli.speed
        time.sleep(max(0.0, sim.get_physics_dt() - (time.time() - start)))


if __name__ == "__main__":
    main()
    simulation_app.close()

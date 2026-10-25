# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Convert a soma-retargeter H2 CSV clip into the motion-tracking reference (``.npz``) of the H2 tracking task.

The clip is resampled to the control rate, canonicalized (frame 0 at the origin, facing +X), the joints the tracking
policy does not control are zeroed, and the clip is lifted so its lowest foot touches the ground. It is then replayed
kinematically on the Isaac Lab H2 (states written, no physics) to record every body's world pose and velocity.

.. code-block:: bash

    python scripts/tools/h2_csv_to_npz.py --headless \
        --input_file source/legged_lab_tasks/legged_lab_tasks/data/motions/h2_retarget/flash_step.csv \
        --output_file source/legged_lab_tasks/legged_lab_tasks/data/motions/h2_retarget/flash_step.npz
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Replay a soma-retargeter H2 CSV and save the tracking reference.")
parser.add_argument("--input_file", type=str, required=True, help="soma-retargeter CSV clip.")
parser.add_argument("--output_file", type=str, required=True, help="Output .npz path.")
parser.add_argument("--input_fps", type=float, default=30.0, help="Frame rate of the CSV (that of the source BVH).")
parser.add_argument("--output_fps", type=float, default=50.0, help="Output frame rate (the env control rate).")
parser.add_argument("--settle_time", type=float, default=1.0, help="Time to settle the default pose (s).")
parser.add_argument(
    "--ground_window",
    type=float,
    default=0.3,
    help="Per-frame ground correction window (s): within each window the lowest sole point is put on the ground"
    " (flight inside a window is kept). 0 applies one offset to the whole clip.",
)
parser.add_argument("--contact_height", type=float, default=0.02, help="Reference foot-contact sole height (m).")
parser.add_argument("--contact_speed", type=float, default=0.3, help="Reference foot-contact speed (m/s).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import csv
import os
import re

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass

from legged_lab_tasks.assets import H2_CFG
from legged_lab_tasks.tasks.manager_based.locomotion.h2_track.track_env_cfg import TRACK_LOCKED_JOINTS

FOOT_BODIES = ("left_ankle_pitch_link", "right_ankle_pitch_link")
SOLE_CORNERS = {
    "left_ankle_pitch_link": [(x, y, -0.0483) for x in (-0.078, 0.158) for y in (-0.004, 0.078)],
    "right_ankle_pitch_link": [(x, y, -0.0483) for x in (-0.078, 0.158) for y in (-0.078, 0.004)],
}
"""Sole corners in the foot frame (from the H2 ``*_ankle_pitch_link`` meshes)."""


@configclass
class ReplaySceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    robot: ArticulationCfg = H2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


def load_clip(path, input_fps, output_fps, joint_names):
    """Root pose (pos, wxyz quat) and joint positions (in ``joint_names`` order) resampled to ``output_fps``."""
    with open(path, newline="") as f:
        header = next(csv.reader(f))
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    missing = [name for name in joint_names if name not in header]
    if missing:
        raise ValueError(f"Robot joints {missing} not in {path}")
    pos = data[:, 1:4] * 0.01
    rot = Rotation.from_euler("xyz", data[:, 4:7], degrees=True)
    joint_pos = np.deg2rad(data[:, [header.index(name) for name in joint_names]])

    t_in = np.arange(len(data)) / input_fps
    t_out = np.arange(0.0, t_in[-1] + 1e-9, 1.0 / output_fps)
    pos = np.stack([np.interp(t_out, t_in, pos[:, i]) for i in range(3)], -1)
    joint_pos = np.stack([np.interp(t_out, t_in, joint_pos[:, i]) for i in range(joint_pos.shape[1])], -1)
    rot = Slerp(t_in, rot)(t_out)

    # Canonicalize: frame 0 at the xy origin, facing +X.
    yaw0 = rot[0].as_euler("ZYX")[0]
    align = Rotation.from_euler("z", -yaw0)
    pos[:, :2] -= pos[0, :2]
    pos = align.apply(pos)
    rot = align * rot
    quat = rot.as_quat()[:, [3, 0, 1, 2]]  # xyzw -> wxyz
    return pos, quat, joint_pos


def foot_sole_z(body_pos, body_quat, foot_ids):
    """Per frame and foot, the lowest sole-corner height ``(T, 2)``; ``body_pos/quat`` are ``(T, B, 3/4)`` (wxyz)."""
    lowest = np.full((len(body_pos), len(foot_ids)), np.inf)
    for k, (foot_id, name) in enumerate(zip(foot_ids, FOOT_BODIES)):
        rot = Rotation.from_quat(body_quat[:, foot_id][:, [1, 2, 3, 0]])
        for corner in SOLE_CORNERS[name]:
            lowest[:, k] = np.minimum(lowest[:, k], body_pos[:, foot_id, 2] + rot.apply(corner)[:, 2])
    return lowest


def lowest_sole_z(body_pos, body_quat, foot_ids):
    """Per frame, the lowest sole-corner height over both feet."""
    return foot_sole_z(body_pos, body_quat, foot_ids).min(-1)


def finite_diff(x, dt):
    return np.gradient(x, dt, axis=0)


def angular_velocity(quat, dt):
    """World angular velocity of a ``(T, ..., 4)`` wxyz quaternion sequence (central differences)."""
    q = torch.as_tensor(quat, dtype=torch.float64)
    w = torch.empty(q.shape[:-1] + (3,), dtype=torch.float64)
    rel = lambda a, b: math_utils.axis_angle_from_quat(  # noqa: E731
        math_utils.quat_mul(a.reshape(-1, 4), math_utils.quat_inv(b.reshape(-1, 4)))
    ).reshape(a.shape[:-1] + (3,))
    w[1:-1] = rel(q[2:], q[:-2]) / (2 * dt)
    w[0] = rel(q[1], q[0]) / dt
    w[-1] = rel(q[-1], q[-2]) / dt
    return w.numpy()


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device=args_cli.device))
    scene = InteractiveScene(ReplaySceneCfg(num_envs=1, env_spacing=2.0))
    sim.reset()
    robot = scene["robot"]
    joint_names = list(robot.joint_names)
    body_names = list(robot.body_names)
    foot_ids = [body_names.index(name) for name in FOOT_BODIES]
    device = robot.device

    def pose_bodies(root_pos, root_quat, joint_pos):
        """World pose of every body for one kinematic state."""
        root = robot.data.default_root_state.clone()
        root[:, :3] = torch.as_tensor(root_pos, dtype=torch.float32, device=device)
        root[:, 3:7] = torch.as_tensor(root_quat, dtype=torch.float32, device=device)
        root[:, 7:] = 0.0
        q = torch.as_tensor(joint_pos, dtype=torch.float32, device=device)[None]
        robot.write_root_state_to_sim(root)
        robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        sim.render()  # no physics: a kinematic replay
        scene.update(sim.get_physics_dt())
        return robot.data.body_pos_w[0].cpu().numpy().copy(), robot.data.body_quat_w[0].cpu().numpy().copy()

    pos, quat, joint_pos = load_clip(args_cli.input_file, args_cli.input_fps, args_cli.output_fps, joint_names)
    dt = 1.0 / args_cli.output_fps
    # The tracking policy does not control these joints (they are locked at 0 in the environment).
    locked = [i for i, name in enumerate(joint_names) if any(re.fullmatch(p, name) for p in TRACK_LOCKED_JOINTS)]
    joint_pos[:, locked] = 0.0
    limits = robot.data.joint_pos_limits[0].cpu().numpy()
    joint_pos = np.clip(joint_pos, limits[:, 0], limits[:, 1])

    # Standing foot height: hold the default pose under physics until the robot settles on the ground. (A kinematic
    # pose cannot give it: the foot frame sits above the sole by an amount set by the collision geometry.)
    root = robot.data.default_root_state.clone()
    robot.write_root_state_to_sim(root)
    robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    for _ in range(int(args_cli.settle_time / sim.get_physics_dt())):
        robot.set_joint_position_target(robot.data.default_joint_pos)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(sim.get_physics_dt())
    ground_z = lowest_sole_z(
        robot.data.body_pos_w[0].cpu().numpy()[None], robot.data.body_quat_w[0].cpu().numpy()[None], foot_ids
    )[0]
    print(f"[INFO] Settled pelvis z {robot.data.root_pos_w[0, 2].item():.3f} m, lowest sole z {ground_z:.4f} m", flush=True)

    body_pos, body_quat = [], []
    for t in range(len(pos)):
        p, q = pose_bodies(pos[t], quat[t], joint_pos[t])
        body_pos.append(p)
        body_quat.append(q)
    body_pos, body_quat = np.stack(body_pos), np.stack(body_quat)
    # Put the clip on the ground: the retarget's ground height drifts, so the lowest sole point of each window of
    # frames is moved to the settled sole height (one offset for the whole clip if ground_window is 0).
    sole_z = lowest_sole_z(body_pos, body_quat, foot_ids)
    if args_cli.ground_window > 0:
        half = max(1, int(round(args_cli.ground_window * args_cli.output_fps / 2)))
        padded = np.pad(sole_z, half, mode="edge")
        window_min = np.array([padded[t : t + 2 * half + 1].min() for t in range(len(sole_z))])
        offset = ground_z - np.convolve(np.pad(window_min, half, mode="edge"), np.ones(2 * half + 1) / (2 * half + 1), "valid")
    else:
        offset = np.full(len(sole_z), ground_z - sole_z.min())
    body_pos[..., 2] += offset[:, None]
    pos[:, 2] += offset
    # Unify the quaternion hemisphere along time so finite differences stay small.
    for t in range(1, len(body_quat)):
        flip = (body_quat[t] * body_quat[t - 1]).sum(-1) < 0
        body_quat[t, flip] *= -1

    # Reference foot contact: the sole within contact_height of the ground and the foot moving slower than contact_speed.
    foot_z = foot_sole_z(body_pos, body_quat, foot_ids) - ground_z
    foot_speed = np.linalg.norm(finite_diff(body_pos[:, foot_ids, :2], dt), axis=-1)
    foot_contact = (foot_z < args_cli.contact_height) & (foot_speed < args_cli.contact_speed)

    root_id = body_names.index("pelvis")
    if np.abs(body_pos[:, root_id] - pos).max() > 1e-3:
        raise RuntimeError("Kinematic replay root does not match the written root pose")

    out = {
        "fps": np.array(args_cli.output_fps),
        "joint_names": np.array(joint_names),
        "body_names": np.array(body_names),
        "joint_pos": joint_pos.astype(np.float32),
        "joint_vel": finite_diff(joint_pos, dt).astype(np.float32),
        "body_pos_w": body_pos.astype(np.float32),
        "body_quat_w": body_quat.astype(np.float32),
        "body_lin_vel_w": finite_diff(body_pos, dt).astype(np.float32),
        "body_ang_vel_w": angular_velocity(body_quat, dt).astype(np.float32),
        "foot_names": np.array(FOOT_BODIES),
        "foot_contact": foot_contact,
    }
    os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(args_cli.output_file))), exist_ok=True)
    np.savez(os.path.expanduser(args_cli.output_file), **out)
    print(f"[INFO] Saved {len(pos)} frames at {args_cli.output_fps} Hz ({(len(pos) - 1) * dt:.2f} s)")
    print(f"[INFO] Ground offset range [{offset.min():+.3f}, {offset.max():+.3f}] m", flush=True)
    print(f"[INFO] Foot contact fraction {dict(zip(FOOT_BODIES, foot_contact.mean(0).round(2)))}", flush=True)
    print(f"[INFO] Pelvis z range [{pos[:, 2].min():.3f}, {pos[:, 2].max():.3f}] m")
    print(f"[INFO] Bodies: {body_names}", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()

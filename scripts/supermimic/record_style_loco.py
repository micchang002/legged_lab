# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Record a ``train_style_loco.py`` checkpoint on each sub-terrain at one terrain level, under a fixed forward command.

Uses the robot's play configuration with the training terrain grid (10 levels), one env per sub-terrain, pinned to
level ``--level`` (row ``i`` has difficulty ``i / 10``). The command is ``--lin_vel_x`` forward, no lateral command,
heading world +X. For each sub-terrain, the first episode of its env is recorded from a camera following it; the video
is kept only if the episode reaches the timeout (no termination), else the episode is retried (all envs are reset, so
the domain randomization and spawn pose change), up to ``--attempts`` times.

Videos go to ``<checkpoint>_level<level>_vx<lin_vel_x>/<sub-terrain>.mp4``.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--level", type=int, default=5)
parser.add_argument("--lin_vel_x", type=float, default=0.8)
parser.add_argument("--attempts", type=int, default=5, help="episodes tried per sub-terrain")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
simulation_app = AppLauncher(args_cli).app

import os  # noqa: E402

import imageio  # noqa: E402
import torch  # noqa: E402

import legged_lab_tasks.supermimic.networks as networks  # noqa: E402
from legged_lab_tasks.mdp.terrain_masks import terrain_column_mask  # noqa: E402
from legged_lab_tasks.supermimic.locomotion import HIMPolicy  # noqa: E402
from legged_lab_tasks.supermimic.mdp import unflatten_state  # noqa: E402
from legged_lab_tasks.supermimic.robots import ROBOTS  # noqa: E402
from legged_lab_tasks.tasks.manager_based.locomotion.h2_him.terrains import wmp_go1_terrain_cfg  # noqa: E402


def make_cfg(robot):
    """Play configuration with the training terrain grid and a fixed forward command."""
    cfg = robot.play_env_cfg()
    cfg.scene.terrain.terrain_generator = wmp_go1_terrain_cfg(num_rows=10)
    names = list(cfg.scene.terrain.terrain_generator.sub_terrains)
    cfg.scene.num_envs = len(names)
    command = cfg.commands.base_velocity
    command.rel_standing_envs = 0.0
    for ranges in (command.ranges, command.terrain_ranges):
        ranges.lin_vel_x = (args_cli.lin_vel_x, args_cli.lin_vel_x)
        ranges.lin_vel_y = (0.0, 0.0)
        ranges.heading = (0.0, 0.0)
    cfg.viewer.origin_type, cfg.viewer.asset_name, cfg.viewer.env_index = "asset_root", "robot", 0
    cfg.viewer.eye, cfg.viewer.lookat = robot.video_eye, (0.0, 0.0, 0.0)
    return cfg, names


def pin_terrains(env, names):
    """Env ``i`` on the first column of sub-terrain ``names[i]``, at level ``--level``."""
    terrain = env.scene.terrain
    for i, name in enumerate(names):
        terrain.terrain_types[i] = int(terrain_column_mask(env, (name,)).nonzero()[0])
    terrain.terrain_levels[:] = args_cli.level
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]


@torch.no_grad()
def episode(env, mdp, pi, hist, k, path):
    """Run all envs from a reset until env ``k``'s episode ends, recording it to ``path``; whether it timed out."""
    env.reset()
    env.viewport_camera_controller.set_view_env_index(k)
    writer = imageio.get_writer(path, fps=round(1 / env.step_dt))
    obs_hist = None
    while simulation_app.is_running():
        S = unflatten_state(env.robot_state())
        cmd, _, _ = env.command_state()
        o = mdp.obs(S, env.action_manager.action.clone(), cmd)
        fresh = env.episode_length_buf == 0
        if obs_hist is None:
            obs_hist = o.unsqueeze(1).repeat(1, hist, 1)
        obs_hist = torch.where(
            fresh[:, None, None], o.unsqueeze(1).expand_as(obs_hist), torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), 1)
        )
        _, _, term, trunc, _ = env.step(pi(obs_hist, mdp.scan(S)))
        if term[k] or trunc[k]:
            break
        writer.append_data(env.render())  # not after the episode end, whose frame shows the reset robot
    writer.close()
    return bool(trunc[k] and not term[k])


def main():
    ck = torch.load(args_cli.checkpoint, map_location="cpu")
    robot = ROBOTS[ck["args"]["robot"]]
    networks.AMP_DTYPE = torch.bfloat16 if ck["args"]["amp"] == "bf16" else None
    cfg, names = make_cfg(robot)
    env = robot.env(cfg, render_mode="rgb_array")
    pin_terrains(env, names)
    mdp = robot.mdp(env)
    hist = ck["args"]["hist"]
    pi = HIMPolicy(mdp.obs_dim, mdp.scan_dim, mdp.num_joints, hist=hist).to(env.device)
    pi.load_state_dict(ck["pi"])
    out_dir = f"{os.path.splitext(args_cli.checkpoint)[0]}_level{args_cli.level}_vx{args_cli.lin_vel_x}"
    os.makedirs(out_dir, exist_ok=True)
    print(f"[record] {args_cli.checkpoint} ({ck['args']['robot']}), iteration {ck['iteration']}: level "
          f"{args_cli.level}, lin_vel_x {args_cli.lin_vel_x} m/s -> {out_dir}", flush=True)  # fmt: skip

    results = {}
    for k, name in enumerate(names):
        path = os.path.join(out_dir, f"{name}.mp4")
        for attempt in range(1, args_cli.attempts + 1):
            ok = episode(env, mdp, pi, hist, k, path)
            causes = [n for n in robot.terminations if env.termination_manager.get_term(n)[k]]
            print(f"[record] {name:22s} attempt {attempt}: {'timeout' if ok else f'terminated {causes}'}", flush=True)
            if ok:
                break
            os.remove(path)
        results[name] = attempt if ok else None

    print("[record] summary (attempts until a 20 s episode):", flush=True)
    for name, attempt in results.items():
        print(f"[record]   {name:22s} {attempt if attempt else f'none in {args_cli.attempts}'}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()

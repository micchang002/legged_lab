# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Play a SuperMimic checkpoint of ``h2_him`` and score it.

Uses the play configuration of the checkpoint's terrain (a random grid of levels, no observation noise or pushes) with
the deterministic policy, once per env (the envs differ in their terrain and domain randomization). Reports the
fraction of envs that reach the 20 s timeout, the termination causes, and the mean reward terms until each env's first
episode end.

With ``--video``, the first episode of env ``--video_env`` is recorded from a camera following its root, to
``<checkpoint>_env<video_env>.mp4``.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=50)
parser.add_argument("--video", action="store_true", help="record the first episode of --video_env, camera following it")
parser.add_argument("--video_env", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.video:
    args_cli.enable_cameras = True
simulation_app = AppLauncher(args_cli).app

import os  # noqa: E402

import imageio  # noqa: E402
import torch  # noqa: E402

import legged_lab_tasks.supermimic.locomotion as loco  # noqa: E402
import legged_lab_tasks.supermimic.networks as networks  # noqa: E402
from legged_lab_tasks.supermimic.locomotion import HIMPolicy, LocomotionEnv, VelocityMDP  # noqa: E402
from legged_lab_tasks.supermimic.mdp import unflatten_state  # noqa: E402
from legged_lab_tasks.tasks.manager_based.locomotion.h2_him.supermimic_env_cfg import (  # noqa: E402
    H2HIMSuperMimicEnvCfg_PLAY,
    H2HIMSuperMimicH1TerrainEnvCfg_PLAY,
)


@torch.no_grad()
def main():
    ck = torch.load(args_cli.checkpoint, map_location="cpu")
    networks.AMP_DTYPE = torch.bfloat16 if ck["args"]["amp"] == "bf16" else None
    cfg = H2HIMSuperMimicEnvCfg_PLAY() if ck["args"]["terrain"] == "wmp" else H2HIMSuperMimicH1TerrainEnvCfg_PLAY()
    cfg.scene.num_envs = args_cli.num_envs
    writer = None
    if args_cli.video:
        cfg.viewer.origin_type, cfg.viewer.asset_name, cfg.viewer.env_index = "asset_root", "robot", args_cli.video_env
        cfg.viewer.eye, cfg.viewer.lookat = (1.5, -3.0, 0.8), (0.0, 0.0, 0.0)
        stem = os.path.splitext(args_cli.checkpoint)[0]
        video_path = f"{stem}_env{args_cli.video_env}.mp4"
    env = LocomotionEnv(cfg, render_mode="rgb_array" if args_cli.video else None)
    env.reset()
    if args_cli.video:
        writer = imageio.get_writer(video_path, fps=round(1 / env.step_dt))
    mdp = VelocityMDP(env)
    hist = ck["args"]["hist"]
    pi = HIMPolicy(mdp.obs_dim, mdp.scan_dim, mdp.num_joints, hist=hist).to(env.device)
    pi.load_state_dict(ck["pi"])
    print(f"[play] {args_cli.checkpoint}: iteration {ck['iteration']}, {ck['wall_time'] / 3600:.2f} h", flush=True)

    N = env.num_envs
    first = torch.zeros(N, dtype=torch.bool, device=env.device)
    timed_out = torch.zeros(N, dtype=torch.bool, device=env.device)
    causes = {name: 0 for name in loco.TERMINATIONS}
    sums, steps = {}, torch.zeros(N, device=env.device)
    obs_hist = None
    while simulation_app.is_running() and not first.all():
        S = unflatten_state(env.robot_state())
        cmd, _, _ = env.command_state()
        times = env.foot_times()
        a_prev = env.action_manager.action.clone()
        o = mdp.obs(S, a_prev, cmd)
        fresh = env.episode_length_buf == 0
        if obs_hist is None:
            obs_hist = o.unsqueeze(1).repeat(1, hist, 1)
        obs_hist = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(obs_hist), torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), 1))
        a = pi(obs_hist, mdp.scan(S))
        xi = env.sim_context()
        _, _, term, trunc, _ = env.step(a)
        s1 = env.robot_state()
        if env.terminal_ids is not None:
            s1[env.terminal_ids] = env.terminal_state
        S1 = unflatten_state(s1)
        bodies1 = mdp.bodies(S1, xi)
        _, terms = mdp.reward(S, S1, cmd, a, a_prev, mdp.foot_times(times, bodies1), bodies1, terms=True)
        live = ~first
        for k, v in terms.items():
            sums[k] = sums.get(k, torch.zeros(N, device=env.device)) + v * live
        steps += live
        done = term | trunc
        if writer is not None:
            v = args_cli.video_env
            if live[v] and not done[v]:  # the frame after the episode end shows the reset robot
                writer.append_data(env.render())
            if done[v]:
                writer.close()
                writer = None
                print(f"[play] video of env {v}: {video_path}", flush=True)
        timed_out |= trunc & live
        for name in causes:
            causes[name] += int((env.termination_manager.get_term(name) & live).sum())
        first |= done
    if writer is not None:
        writer.close()
    print(f"[play] reached the timeout: {timed_out.float().mean():.3f} of {N} envs; mean {steps.mean().item():.0f} "
          f"steps; terminations: {causes}", flush=True)
    for k, v in sums.items():
        print(f"[play]   {k:26s} {(v / steps.clamp(min=1)).mean():.4f}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()

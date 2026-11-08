# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Play a SuperMimic checkpoint of ``a1_parkour`` and score it.

Uses the play configuration (a random grid of levels, no observation noise or pushes) with the deterministic policy,
once per env (the envs differ in their terrain and domain randomization). Reports the fraction of envs that reach the
20 s timeout, the termination causes, and the mean model reward terms and environment reward terms until each env's
first episode end (they differ where the heads approximate the environment: ``feet_air_time``, ``torques_l2``,
``dof_acc_l2``).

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

import legged_lab_tasks.supermimic.a1_locomotion as loco  # noqa: E402
import legged_lab_tasks.supermimic.networks as networks  # noqa: E402
from legged_lab_tasks.supermimic.a1_locomotion import A1LocomotionEnv, A1VelocityMDP  # noqa: E402
from legged_lab_tasks.supermimic.locomotion import HIMPolicy  # noqa: E402
from legged_lab_tasks.supermimic.mdp import unflatten_state  # noqa: E402
from legged_lab_tasks.tasks.manager_based.locomotion.a1_parkour.supermimic_env_cfg import (  # noqa: E402
    A1ParkourSuperMimicEnvCfg_PLAY,
)


@torch.no_grad()
def main():
    ck = torch.load(args_cli.checkpoint, map_location="cpu")
    networks.AMP_DTYPE = torch.bfloat16 if ck["args"]["amp"] == "bf16" else None
    cfg = A1ParkourSuperMimicEnvCfg_PLAY()
    cfg.scene.num_envs = args_cli.num_envs
    writer = None
    if args_cli.video:
        cfg.viewer.origin_type, cfg.viewer.asset_name, cfg.viewer.env_index = "asset_root", "robot", args_cli.video_env
        cfg.viewer.eye, cfg.viewer.lookat = (1.0, -1.5, 0.5), (0.0, 0.0, 0.0)
        stem = os.path.splitext(args_cli.checkpoint)[0]
        video_path = f"{stem}_env{args_cli.video_env}.mp4"
    env = A1LocomotionEnv(cfg, render_mode="rgb_array" if args_cli.video else None)
    env.reset()
    if args_cli.video:
        writer = imageio.get_writer(video_path, fps=round(1 / env.step_dt))
    mdp = A1VelocityMDP(env)
    hist = ck["args"]["hist"]
    pi = HIMPolicy(mdp.obs_dim, mdp.scan_dim, mdp.num_joints, hist=hist).to(env.device)
    pi.load_state_dict(ck["pi"])
    print(f"[play] {args_cli.checkpoint}: iteration {ck['iteration']}, {ck['wall_time'] / 3600:.2f} h", flush=True)

    N = env.num_envs
    rm = env.reward_manager
    first = torch.zeros(N, dtype=torch.bool, device=env.device)
    timed_out = torch.zeros(N, dtype=torch.bool, device=env.device)
    causes = {name: 0 for name in loco.A1_TERMINATIONS}
    sums, env_sums, steps = {}, {}, torch.zeros(N, device=env.device)
    obs_hist = None
    while simulation_app.is_running() and not first.all():
        S = unflatten_state(env.robot_state())
        cmd, _, _ = env.command_state()
        times = env.foot_times()
        a_prev = env.action_manager.action.clone()
        a_prev2 = env.action_manager.prev_action.clone()
        o = mdp.obs(S, a_prev, cmd)
        fresh = env.episode_length_buf == 0
        if obs_hist is None:
            obs_hist = o.unsqueeze(1).repeat(1, hist, 1)
        obs_hist = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(obs_hist), torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), 1))
        a = pi(obs_hist, mdp.scan(S))
        xi = env.sim_context()
        bodies = mdp.bodies(S, xi)
        _, _, term, trunc, _ = env.step(a)
        s1 = env.robot_state()
        if env.terminal_ids is not None:
            s1[env.terminal_ids] = env.terminal_state
        S1 = unflatten_state(s1)
        _, terms = mdp.reward(S, S1, cmd, a, a_prev, a_prev2, xi, times, bodies, mdp.bodies(S1, xi), terms=True)
        live = ~first
        for k, v in terms.items():
            sums[k] = sums.get(k, torch.zeros(N, device=env.device)) + v * live
            env_v = rm._step_reward[:, rm.active_terms.index(k)] / getattr(cfg.rewards, k).weight
            env_sums[k] = env_sums.get(k, torch.zeros(N, device=env.device)) + env_v * live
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
    print(f"[play]   {'term':26s} {'model':>10s} {'env':>10s}", flush=True)
    for k, v in sums.items():
        n = steps.clamp(min=1)
        print(f"[play]   {k:26s} {(v / n).mean():10.4f} {(env_sums[k] / n).mean():10.4f}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()

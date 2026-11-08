# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Play a SuperMimic checkpoint on ``h2_track`` and score it.

Uses the ``h2_track`` play configuration (the whole clip from frame 0, no observation noise or pushes, the reference
drawn as spheres) with the deterministic policy, once per env (the envs differ in their domain randomization).
Reports the fraction of envs that reach the end of the clip and the mean tracking terms until each env's first
episode end.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=16)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import torch  # noqa: E402

import legged_lab_tasks.supermimic.networks as networks  # noqa: E402
from legged_lab_tasks.supermimic.env import TrackingEnv  # noqa: E402
from legged_lab_tasks.supermimic.mdp import TrackingMDP, unflatten_state  # noqa: E402
from legged_lab_tasks.supermimic.networks import Policy  # noqa: E402
from legged_lab_tasks.tasks.manager_based.locomotion.h2_track.track_env_cfg import H2TrackFlatEnvCfg_PLAY, use_clip  # noqa: E402


@torch.no_grad()
def main():
    ck = torch.load(args_cli.checkpoint, map_location="cpu")
    networks.AMP_DTYPE = torch.bfloat16 if ck["args"]["amp"] == "bf16" else None
    cfg = H2TrackFlatEnvCfg_PLAY()
    use_clip(cfg, ck["args"].get("clip", "flash_step"))  # the clip the checkpoint was trained on
    cfg.scene.num_envs = args_cli.num_envs
    env = TrackingEnv(cfg)
    env.reset()
    mdp = TrackingMDP(env)
    hist = ck["args"]["hist"]
    pi = Policy(mdp.obs_dim, mdp.goal_dim, mdp.num_joints, hist=hist).to(env.device)
    pi.load_state_dict(ck["pi"])
    print(f"[play] {args_cli.checkpoint}: iteration {ck['iteration']}, {ck['wall_time'] / 3600:.2f} h", flush=True)

    N = env.num_envs
    first = torch.zeros(N, dtype=torch.bool, device=env.device)
    completed = torch.zeros(N, dtype=torch.bool, device=env.device)
    sums, steps = {}, torch.zeros(N, device=env.device)
    obs_hist = None
    while simulation_app.is_running() and not first.all():
        S = unflatten_state(env.robot_state())
        f = env.command.time_steps.clone()
        a_prev = env.action_manager.action.clone()
        o = mdp.obs(S, a_prev)
        fresh = env.episode_length_buf == 0
        if obs_hist is None:
            obs_hist = o.unsqueeze(1).repeat(1, hist, 1)
        obs_hist = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(obs_hist), torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), 1))
        a = pi(obs_hist, mdp.goal(S, f))
        xi = env.sim_context()
        _, _, term, trunc, _ = env.step(a)
        s1 = env.robot_state()
        if env.terminal_ids is not None:
            s1[env.terminal_ids] = env.terminal_state
        _, terms = mdp.reward(unflatten_state(s1), f, a, a_prev, xi=xi, terms=True)
        live = ~first
        for k, v in terms.items():
            sums[k] = sums.get(k, torch.zeros(N, device=env.device)) + v * live
        steps += live
        done = term | trunc
        completed |= done & live & env.termination_manager.get_term("motion_end")
        first |= done
    frames = steps.mean().item()
    print(f"[play] completed the clip: {completed.float().mean():.3f} of {N} envs; mean {frames:.0f} steps "
          f"of {mdp.num_frames - 1}", flush=True)
    for k, v in sums.items():
        print(f"[play]   {k:26s} {(v / steps.clamp(min=1)).mean():.4f}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()

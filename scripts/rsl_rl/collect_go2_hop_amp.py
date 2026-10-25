# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Collect successful Go2 platform hops from a trained PPO checkpoint as WMP AMP clips."""

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-Hop-Platform-Unitree-Go2-Play-v0")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output_dir", type=Path, default=Path("datasets/go2_platform_hop"))
parser.add_argument("--num_clips", type=int, default=100)
parser.add_argument("--max_steps", type=int, default=30000, help="Bound collection when the policy cannot hop.")
parser.add_argument("--min_frames", type=int, default=25)
parser.add_argument(
    "--terrain_level", type=int, choices=range(10), help="Collect one height; otherwise sample all ten."
)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if not args_cli.checkpoint:
    parser.error("--checkpoint is required: train the hopping task before collecting demonstrations")
if min(args_cli.num_envs, args_cli.num_clips, args_cli.max_steps) <= 0 or args_cli.min_frames < 3:
    parser.error("Environment, clip and step counts must be positive; --min_frames must be at least 3")
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import importlib.metadata

import gymnasium as gym
import torch
from packaging.version import Version
from rsl_rl.runners import OnPolicyRunner

from isaaclab.utils.assets import retrieve_file_path

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2_hop.env import Go2HopEnv
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2_hop.motion import write_motion
from isaaclab_tasks.utils.hydra import hydra_task_config

import legged_lab_tasks.tasks  # noqa: F401


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device or env_cfg.sim.device
    env_cfg.curriculum.terrain_levels = None
    # Required by the exact row -> platform-height mapping used in this task.
    env_cfg.scene.terrain.terrain_generator.curriculum = True
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    installed_version = importlib.metadata.version("rsl-rl-lib")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        raw = env.unwrapped
        if not isinstance(raw, Go2HopEnv):
            raise ValueError("This collector requires the Go2 platform hopping task")
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        if args_cli.terrain_level is not None:
            terrain = raw.scene.terrain
            terrain.terrain_levels[:] = args_cli.terrain_level
            terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
            raw.scene.env_origins[:] = terrain.env_origins
            env.reset()
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=raw.device)
        runner.load(retrieve_file_path(args_cli.checkpoint))
        policy = runner.get_inference_policy(device=raw.device)
        obs = env.get_observations()
        raw.amp_recording = True
        buffers = [[frame] for frame in raw.amp_frames().detach().cpu().numpy()]
        saved = rejected = 0
        for step in range(args_cli.max_steps):
            if not simulation_app.is_running():
                break
            with torch.inference_mode():
                obs, _, dones, _ = env.step(policy(obs))
                if Version(installed_version) >= Version("4.0.0"):
                    policy.reset(dones)
                else:
                    runner.alg.policy.reset(dones)
                current = raw.amp_frames().cpu().numpy()
            ended = {}
            if raw.amp_terminal is not None:
                terminal = {key: value.cpu().numpy() for key, value in raw.amp_terminal.items()}
                ended = {int(env_id): i for i, env_id in enumerate(terminal["ids"])}
            for env_id, frame in enumerate(current):
                if env_id not in ended:
                    buffers[env_id].append(frame.copy())
                    continue
                i = ended[env_id]
                # Append the terminal physics state, never the reset pose returned by step().
                buffers[env_id].append(terminal["frames"][i])
                if terminal["success"][i] and saved < args_cli.num_clips:
                    try:
                        path = write_motion(
                            args_cli.output_dir,
                            buffers[env_id],
                            raw.step_dt,
                            terrain_level=int(terminal["levels"][i]),
                            min_frames=args_cli.min_frames,
                        )
                    except ValueError as error:
                        rejected += 1
                        print(f"[WARNING] Rejected clip: {error}")
                    else:
                        saved += 1
                        print(f"[INFO] Saved {saved}/{args_cli.num_clips}: {path}")
                else:
                    rejected += 1
                buffers[env_id] = [frame.copy()]
            if saved >= args_cli.num_clips:
                break
            if (step + 1) % 1000 == 0:
                print(f"[INFO] Step {step + 1}: {saved} saved, {rejected} rejected episodes", flush=True)
        print(f"[INFO] Collection finished: {saved} clips, {rejected} rejected episodes in {args_cli.output_dir}")
        if saved < args_cli.num_clips:
            raise RuntimeError(
                f"Collected only {saved}/{args_cli.num_clips} successful hops. "
                "Train longer, choose a lower --terrain_level, or increase --max_steps."
            )
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()

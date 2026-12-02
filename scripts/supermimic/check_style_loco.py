# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Check what ``train_style_loco.py`` takes from a robot (:mod:`legged_lab_tasks.supermimic.robots`) against the
environment.

Steps the robot's SuperMimic environment with random actions and compares, on the logged states: the AMP features with
the AMP environment's (``motion_observation``), the reward terms (through the shared ``reward`` signature) with the
reward manager's, and the analytic terminations with the termination manager's. With a conditional discriminator, it
also lists the motion class of the robots on each terrain.

The height map, observation and contact model are checked by the robot's own script (``check_a1_him_mdp.py``,
``check_h2_him_mdp.py``).
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--robot", type=str, required=True, choices=["a1", "h2"])
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--action_std", type=float, default=0.5)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import torch  # noqa: E402

from legged_lab_tasks.amp import motion_observation  # noqa: E402
from legged_lab_tasks.mdp.terrain_masks import terrain_column_mask  # noqa: E402
from legged_lab_tasks.supermimic.mdp import unflatten_state  # noqa: E402
from legged_lab_tasks.supermimic.robots import ROBOTS  # noqa: E402


def main():
    robot = ROBOTS[args_cli.robot]
    cfg = robot.env_cfg()
    cfg.scene.num_envs = args_cli.num_envs
    env = robot.env(cfg)
    env.reset()
    mdp = robot.mdp(env)
    rm, tm = env.reward_manager, env.termination_manager
    err, means = {}, {}

    def track(name, value):
        err[name] = max(err.get(name, 0.0), float(value))

    def add(name, value):
        means.setdefault(name, []).append(float(value))

    if robot.conditional_amp:
        terrain = env.scene.terrain
        classes = robot.amp_class(env)
        print(f"[check] motion classes {cfg.amp_motion_classes}", flush=True)
        for name in terrain.cfg.terrain_generator.sub_terrains:
            mask = terrain_column_mask(env, (name,))[terrain.terrain_types]
            if mask.any():
                got = sorted({cfg.amp_motion_classes[i] for i in classes[mask].tolist()})
                want = cfg.amp_terrain_classes.get(name, cfg.amp_default_class)
                print(f"[check]   {name:22s} {int(mask.sum()):4d} envs -> {got} (cfg: {want})", flush=True)
                track("motion class mismatches", got != [want])

    amp_joint_ids = env.robot.find_joints(cfg.amp_motion_joints, preserve_order=True)[0]
    just_reset = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for _ in range(args_cli.steps):
        S = unflatten_state(env.robot_state())
        xi = env.sim_context()
        cmd, _, _ = env.command_state()
        times = env.foot_times()
        a_prev = env.action_manager.action.clone()
        a_prev2 = env.action_manager.prev_action.clone()
        bodies = mdp.bodies(S, xi)
        # body data is refreshed by the next physics step after a reset, so check the AMP features on the other envs
        if (~just_reset).any():
            amp = mdp.amp_features(S, bodies) - motion_observation(env.robot.data, amp_joint_ids)
            track("AMP features", amp[~just_reset].abs().max())

        a = args_cli.action_std * torch.randn(env.num_envs, mdp.num_joints, device=env.device)
        _, _, term, trunc, _ = env.step(a)
        just_reset = term | trunc
        flat = env.robot_state()
        if env.terminal_ids is not None:
            flat[env.terminal_ids] = env.terminal_state
        S1 = unflatten_state(flat)
        n = ~just_reset  # the terminal states' contacts are not kept

        bodies1 = mdp.bodies(S1, xi)
        model = mdp.reward(S, S1, cmd, a, a_prev, a_prev2, xi, times, bodies, bodies1, terms=True)[1]
        for name in model:
            env_term = rm._step_reward[:, rm.active_terms.index(name)] / getattr(cfg.rewards, name).weight
            add(f"reward {name} mean |diff|", (model[name] - env_term)[n].abs().mean())

        _, done = mdp.termination(S1, bodies1, terms=True)
        for name in robot.terminations:
            track(f"termination {name} mismatches / step", (done[name] != tm.get_term(name)).sum())
            track(f"termination {name} / step", tm.get_term(name).sum())

    for name, value in err.items():
        print(f"[check] {name:44s} max {value:.3e}", flush=True)
    for name, value in means.items():
        print(f"[check] {name:44s} {sum(value) / len(value):.3e}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()

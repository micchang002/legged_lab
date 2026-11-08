# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Check the SuperMimic heads against the ``h2_track`` environment.

Steps the environment with random actions and compares, on the logged states: the analytic observation and command
with the environment's (noise-free critic group), the torch FK with the simulator's body poses and velocities, the
analytic reward terms with the reward manager's, and the analytic termination with the termination manager's.

FK and rewards are evaluated with the simulator's full joint state, which must match the environment to float
precision. The heads hold the locked joints at 0; ``h2_track`` locks them with zero-width position limits, against
which they chatter, so the "locked at 0" rows show how far that moves the reward the policy is trained on.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=200)
parser.add_argument("--action_std", type=float, default=0.5)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import torch  # noqa: E402

from legged_lab_tasks.supermimic.env import TrackingEnv  # noqa: E402
from legged_lab_tasks.supermimic.mdp import TrackingMDP, unflatten_state  # noqa: E402
from legged_lab_tasks.supermimic.rotations import quat_to_mat, rot_angle_sq  # noqa: E402
from legged_lab_tasks.tasks.manager_based.locomotion.h2_track.track_env_cfg import H2TrackFlatEnvCfg  # noqa: E402

TERMINATIONS = ("anchor_pos", "anchor_ori", "ee_body_pos")


def main():
    cfg = H2TrackFlatEnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.events.push_robot = None  # the push lands after the reward, on the logged next state
    env = TrackingEnv(cfg)
    obs, _ = env.reset()
    mdp = TrackingMDP(env)
    robot, rm, tm = env.robot, env.reward_manager, env.termination_manager
    J, ids = mdp.num_joints, mdp.body_ids
    crit = slice(3, 3 + mdp.obs_dim)  # critic group: [base_lin_vel(3), one_step_obs, command(2J), anchor_pos_b(3),
    cmd = slice(3 + mdp.obs_dim, 3 + mdp.obs_dim + 2 * J)  # anchor_ori_b(6), ...]
    ori = slice(cmd.stop + 3, cmd.stop + 9)
    err, gap = {}, {}

    def track(table, name, value):
        table[name] = max(table.get(name, 0.0), float(value))

    xi = env.sim_context()
    com = mdp.kin.com.expand(env.num_envs, -1, -1).clone()
    com[:, mdp.com_body_id] += xi[:, mdp.xi_com]

    def sim_joint_bodies(S):
        """FK with the simulator's full joint state (the locked joints as they are)."""
        return mdp.kin.forward(*S[:4], robot.data.joint_pos, robot.data.joint_vel, ids, com)

    just_reset = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for _ in range(args_cli.steps):
        S = unflatten_state(env.robot_state())
        f = env.command.time_steps.clone()
        a_prev = env.action_manager.action.clone()
        track(err, "obs one_step", (mdp.obs(S, a_prev) - obs["critic"][:, crit]).abs().max())
        g = mdp.goal(S, f)
        track(err, "obs command", (g[:, : 2 * J] - obs["critic"][:, cmd]).abs().max())
        track(err, "obs anchor_ori_b", (g[:, 2 * J :] - obs["critic"][:, ori]).abs().max())
        # body data is refreshed by the next physics step after a reset, so check FK on the other envs
        if (~just_reset).any():
            P, R, V, W = (x[~just_reset] for x in sim_joint_bodies(S))
            n = ~just_reset
            track(err, "fk pos [m]", (P - (robot.data.body_pos_w[n][:, ids] - env.scene.env_origins[n, None])).norm(dim=-1).max())
            track(err, "fk rot [rad]", rot_angle_sq(R, quat_to_mat(robot.data.body_quat_w[n][:, ids])).sqrt().max())
            track(err, "fk com lin vel [m/s]", (V - robot.data.body_lin_vel_w[n][:, ids]).norm(dim=-1).max())
            track(err, "fk ang vel [rad/s]", (W - robot.data.body_ang_vel_w[n][:, ids]).norm(dim=-1).max())

        a = args_cli.action_std * torch.randn(env.num_envs, J, device=env.device)
        obs, _, term, trunc, _ = env.step(a)
        just_reset = term | trunc
        flat = env.robot_state()
        if env.terminal_ids is not None:
            flat[env.terminal_ids] = env.terminal_state
        S1 = unflatten_state(flat)
        # reward terms (the reward manager stores weight * term per step); the terminal states' joints are not kept,
        # so compare on the envs that were not reset
        exact = mdp.reward(S1, f, a, a_prev, bodies=sim_joint_bodies(S1), terms=True)[1]
        locked = mdp.reward(S1, f, a, a_prev, xi=xi, terms=True)[1]
        for name in exact:
            env_term = rm._step_reward[:, rm.active_terms.index(name)] / getattr(cfg.rewards, name).weight
            track(err, f"reward {name}", (exact[name] - env_term)[~just_reset].abs().max())
            track(gap, f"reward {name}", (locked[name] - env_term).abs().mean())
        done = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        for name in TERMINATIONS:
            done |= tm.get_term(name)
        track(err, "termination mismatches / step", (mdp.termination(S1, f) != done).sum())
        track(err, "terminations / step", done.sum())

    for name, value in err.items():
        print(f"[check] {name:34s} max {value:.3e}", flush=True)
    for name, value in gap.items():
        print(f"[check] locked at 0: {name:22s} mean |diff| {value:.3e}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()

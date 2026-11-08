# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Check the SuperMimic heads of ``h2_him`` (:mod:`legged_lab_tasks.supermimic.locomotion`) against the environment.

Steps the environment with random actions and compares, on the logged states: the terrain height map with the height
scanner's ray hits, the analytic observation with the environment's (noise-free critic group), the analytic reward
terms with the reward manager's, and the analytic terminations with the termination manager's.

The contact model is measured against the contact sensor: the foot and torso link heights above the terrain with and
without contact, and how often the contact heights of ``locomotion.py`` agree with the sensor.

Rewards are evaluated with the simulator's full joint state ("exact") and with the locked joints at 0, as the heads
do ("locked at 0"). The contact-based terms differ by the contact model, and ``dof_acc_l2`` by its finite difference.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--action_std", type=float, default=0.5)
parser.add_argument("--terrain", type=str, default="wmp", choices=["wmp", "h1"])
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import torch  # noqa: E402

import legged_lab_tasks.supermimic.locomotion as loco  # noqa: E402
from legged_lab_tasks.supermimic.locomotion import LocomotionEnv, VelocityMDP  # noqa: E402
from legged_lab_tasks.supermimic.mdp import unflatten_state  # noqa: E402
from legged_lab_tasks.tasks.manager_based.locomotion.h2_him.supermimic_env_cfg import (  # noqa: E402
    H2HIMSuperMimicEnvCfg,
    H2HIMSuperMimicH1TerrainEnvCfg,
)


def quantiles(x: list[torch.Tensor]) -> str:
    x = torch.cat(x).float()
    if not len(x):
        return "(none)"
    q = torch.quantile(x[:100_000], torch.tensor([0.01, 0.1, 0.5, 0.9, 0.99], device=x.device))
    return " ".join(f"{v:.3f}" for v in q.tolist()) + f"  (n={len(x)})"


def main():
    cfg = H2HIMSuperMimicEnvCfg() if args_cli.terrain == "wmp" else H2HIMSuperMimicH1TerrainEnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    env = LocomotionEnv(cfg)
    obs, _ = env.reset()
    mdp = VelocityMDP(env)
    robot, rm, tm = env.robot, env.reward_manager, env.termination_manager
    scanner = env.scene.sensors["height_scanner"]
    one_step = slice(3, 3 + mdp.obs_dim)  # critic group: [base_lin_vel(3), one_step_obs, height_scan]
    err, gap, means = {}, {}, {}
    foot_h = {True: [], False: []}
    torso_h = {True: [], False: []}

    def track(table, name, value):
        table[name] = max(table.get(name, 0.0), float(value))

    def add(table, name, value):
        table.setdefault(name, []).append(float(value))

    xi = env.sim_context()
    com = mdp.kin.com.expand(env.num_envs, -1, -1).clone()
    com[:, mdp.com_body_id] += xi[:, mdp.xi_com]

    def sim_joint_bodies(S):
        """FK with the simulator's full joint state (the locked joints as they are)."""
        return mdp.kin.forward(*S[:4], robot.data.joint_pos, robot.data.joint_vel, mdp.fk_ids, com)

    just_reset = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for _ in range(args_cli.steps):
        S = unflatten_state(env.robot_state())
        cmd, heading, heading_env = env.command_state()
        times = env.foot_times()
        a_prev = env.action_manager.action.clone()
        cmd_err = (mdp.command(S, cmd, heading, heading_env) - cmd).abs().amax(-1)
        track(err, "command (recomputed), reset envs", cmd_err[just_reset].max() if just_reset.any() else 0.0)
        track(err, "command (recomputed), other envs", cmd_err[~just_reset].max() if (~just_reset).any() else 0.0)
        track(err, "obs one_step", (mdp.obs(S, a_prev, cmd) - obs["critic"][:, one_step]).abs().max())
        hits = scanner.data.ray_hits_w
        ok = torch.isfinite(hits).all(-1)
        miss = (mdp.terrain(hits[..., :2]) - hits[..., 2]).abs()[ok]
        track(err, "height map vs ray hits [m]", torch.quantile(miss[:100_000], 0.99))
        add(means, "height map vs ray hits > 2 cm", (miss > 0.02).float().mean())
        # body data is refreshed by the next physics step after a reset, so check the base velocity on the other envs
        if (~just_reset).any():
            n = ~just_reset
            v_b = mdp.base_lin_vel(S, sim_joint_bodies(S))
            track(err, "obs base_lin_vel", (v_b - obs["critic"][:, :3])[n].abs().max())

        a = args_cli.action_std * torch.randn(env.num_envs, mdp.num_joints, device=env.device)
        obs, _, term, trunc, _ = env.step(a)
        just_reset = term | trunc
        flat = env.robot_state()
        if env.terminal_ids is not None:
            flat[env.terminal_ids] = env.terminal_state
        S1 = unflatten_state(flat)
        n = ~just_reset  # the terminal states' joints and contacts are not kept

        exact_bodies = sim_joint_bodies(S1)
        locked_bodies = mdp.bodies(S1, xi)
        times1 = mdp.foot_times(times, locked_bodies)
        exact = mdp.reward(S, S1, cmd, a, a_prev, times1, exact_bodies, terms=True)[1]
        locked = mdp.reward(S, S1, cmd, a, a_prev, times1, locked_bodies, terms=True)[1]
        for name in exact:
            env_term = rm._step_reward[:, rm.active_terms.index(name)] / getattr(cfg.rewards, name).weight
            track(err, f"reward {name}", (exact[name] - env_term)[n].abs().max())
            add(gap, f"reward {name}", (locked[name] - env_term)[n].abs().mean())
            add(means, f"env reward {name}", env_term[n].abs().mean())

        _, done = mdp.termination(S1, locked_bodies, terms=True)
        for name in loco.TERMINATIONS:
            track(err, f"termination {name} mismatches / step", (done[name] != tm.get_term(name)).sum())
            track(err, f"termination {name} / step", tm.get_term(name).sum())

        # contact model: link heights above the terrain against the sensor
        P = exact_bodies[0]
        feet = P[:, 1 : 1 + mdp.num_feet]
        h = feet[..., 2] - mdp.terrain(feet[..., :2])
        contact = env.foot_times()[..., 1] > 0
        for c in (True, False):
            foot_h[c].append(h[n][contact[n] == c])
        add(means, "foot contact agreement", ((h < loco.FOOT_CONTACT_HEIGHT) == contact)[n].float().mean())
        torso = P[:, -1]
        th = torso[:, 2] - mdp.terrain(torso[:, :2])
        torso_contact = tm.get_term("base_contact")
        for c in (True, False):
            torso_h[c].append(th[torso_contact == c])

    for name, value in err.items():
        print(f"[check] {name:44s} max {value:.3e}", flush=True)
    for name, value in gap.items():
        print(f"[check] locked at 0: {name:32s} mean |diff| {sum(value) / len(value):.3e}", flush=True)
    for name, value in means.items():
        print(f"[check] {name:44s} mean {sum(value) / len(value):.3e}", flush=True)
    print("[check] link height above terrain, quantiles 1 10 50 90 99 %:")
    for c in (True, False):
        print(f"[check]   foot,  sensor contact {c!s:5s}: {quantiles(foot_h[c])}", flush=True)
    for c in (True, False):
        print(f"[check]   torso, base_contact   {c!s:5s}: {quantiles(torso_h[c])}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()

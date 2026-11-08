# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Check the SuperMimic heads of ``a1_parkour`` (:mod:`legged_lab_tasks.supermimic.a1_locomotion`) against the
environment.

Steps the environment with random actions and compares, on the logged states: the terrain height map with the height
scanner's ray hits, the analytic observation with the environment's (noise-free critic group), the analytic reward
terms with the reward manager's, the analytic terminations with the termination manager's, and the AMP features
with the AMP environment's (``motion_observation``). Prints the ranges of
the sim context's randomized parts.

The contact model is measured against the contact sensor: the foot link heights and the lowest trunk box corner
above the terrain with and without contact, and how often the foot contact height of ``a1_locomotion.py`` agrees with
the sensor. ``feet_air_time``
differs by the contact model, ``dof_acc_l2`` by its finite difference and ``torques_l2`` by its evaluation at the
state after the step.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--action_std", type=float, default=0.5)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import torch  # noqa: E402

from legged_lab_tasks.amp import motion_observation  # noqa: E402

import legged_lab_tasks.supermimic.a1_locomotion as loco  # noqa: E402
from legged_lab_tasks.supermimic.a1_locomotion import A1LocomotionEnv, A1VelocityMDP  # noqa: E402
from legged_lab_tasks.supermimic.mdp import unflatten_state  # noqa: E402
from legged_lab_tasks.tasks.manager_based.locomotion.a1_parkour.supermimic_env_cfg import (  # noqa: E402
    A1ParkourSuperMimicEnvCfg,
)


def quantiles(x: list[torch.Tensor]) -> str:
    x = torch.cat(x).float()
    if not len(x):
        return "(none)"
    q = torch.quantile(x[:100_000], torch.tensor([0.01, 0.1, 0.5, 0.9, 0.99], device=x.device))
    return " ".join(f"{v:.3f}" for v in q.tolist()) + f"  (n={len(x)})"


def main():
    cfg = A1ParkourSuperMimicEnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    env = A1LocomotionEnv(cfg)
    obs, _ = env.reset()
    mdp = A1VelocityMDP(env)
    rm, tm = env.reward_manager, env.termination_manager
    scanner = env.scene.sensors["height_scanner"]
    one_step = slice(3, 3 + mdp.obs_dim)  # critic group: [base_lin_vel(3), one_step_obs, height_scan]
    err, gap, means = {}, {}, {}
    foot_h = {True: [], False: []}
    trunk_h = {True: [], False: []}

    def track(table, name, value):
        table[name] = max(table.get(name, 0.0), float(value))

    def add(table, name, value):
        table.setdefault(name, []).append(float(value))

    J, F = mdp.num_joints, mdp.num_feet
    xi = env.sim_context()
    print(f"[check] sim context: {xi.shape[-1]} = friction {2 * F} + CoM 3 + mass scale {len(env.robot.body_names)} "
          f"+ Kp {J} + Kd {J}", flush=True)  # fmt: skip
    mass = xi[:, mdp.xi_com.stop : -2 * J]
    print(f"[check]   friction  {xi[:, : 2 * F].min():.3f} .. {xi[:, : 2 * F].max():.3f}", flush=True)
    print(f"[check]   CoM       {xi[:, mdp.xi_com].min():.3f} .. {xi[:, mdp.xi_com].max():.3f}", flush=True)
    print(f"[check]   mass, {env.robot.body_names[0]} {mass[:, 0].min():.3f} .. {mass[:, 0].max():.3f}, "
          f"others {mass[:, 1:].min():.3f} .. {mass[:, 1:].max():.3f}", flush=True)  # fmt: skip
    print(f"[check]   nominal Kp {mdp.kp.tolist()}, Kd {mdp.kd.tolist()}, effort {mdp.effort.tolist()}", flush=True)

    amp_joint_ids = env.robot.find_joints(cfg.amp_motion_joints, preserve_order=True)[0]
    just_reset = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for _ in range(args_cli.steps):
        S = unflatten_state(env.robot_state())
        xi = env.sim_context()
        cmd, heading, heading_env = env.command_state()
        times = env.foot_times()
        a_prev = env.action_manager.action.clone()
        a_prev2 = env.action_manager.prev_action.clone()
        bodies = mdp.bodies(S, xi)
        cmd_err = (mdp.command(S, cmd, heading, heading_env) - cmd).abs().amax(-1)
        track(err, "command (recomputed), reset envs", cmd_err[just_reset].max() if just_reset.any() else 0.0)
        track(err, "command (recomputed), other envs", cmd_err[~just_reset].max() if (~just_reset).any() else 0.0)
        track(err, "obs one_step", (mdp.obs(S, a_prev, cmd) - obs["critic"][:, one_step]).abs().max())
        hits = scanner.data.ray_hits_w
        ok = torch.isfinite(hits).all(-1)
        miss = (mdp.terrain(hits[..., :2]) - hits[..., 2]).abs()[ok]
        track(err, "height map vs ray hits [m]", torch.quantile(miss[:100_000], 0.99))
        add(means, "height map vs ray hits > 2 cm", (miss > 0.02).float().mean())
        kp = env.actuator_values("stiffness") / mdp.kp
        add(means, "Kp scale min", kp.min())
        add(means, "Kp scale max", kp.max())
        # body data is refreshed by the next physics step after a reset, so check the base velocity on the other envs
        if (~just_reset).any():
            n = ~just_reset
            track(err, "obs base_lin_vel", (mdp.base_lin_vel(S, bodies) - obs["critic"][:, :3])[n].abs().max())
            amp = mdp.amp_features(S, bodies) - motion_observation(env.robot.data, amp_joint_ids)
            track(err, "AMP features", amp[n].abs().max())

        a = args_cli.action_std * torch.randn(env.num_envs, J, device=env.device)
        obs, _, term, trunc, _ = env.step(a)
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
            track(err, f"reward {name}", (model[name] - env_term)[n].abs().max())
            add(gap, f"reward {name}", (model[name] - env_term)[n].abs().mean())
            add(means, f"env reward {name}", env_term[n].abs().mean())

        _, done = mdp.termination(S1, bodies1, terms=True)
        for name in loco.A1_TERMINATIONS:
            track(err, f"termination {name} mismatches / step", (done[name] != tm.get_term(name)).sum())
            track(err, f"termination {name} / step", tm.get_term(name).sum())

        # contact model: link heights above the terrain against the sensor
        P = bodies1[0]
        feet = P[:, 1 : 1 + F]
        h = feet[..., 2] - mdp.terrain(feet[..., :2])
        contact = env.foot_times()[..., 1] > 0
        for c in (True, False):
            foot_h[c].append(h[n][contact[n] == c])
        add(means, "foot contact agreement", ((h < loco.FOOT_CONTACT_HEIGHT) == contact)[n].float().mean())
        th = mdp.trunk_clearance(bodies1).amin(-1)
        trunk_contact = tm.get_term("base_contact")
        for c in (True, False):
            trunk_h[c].append(th[trunk_contact == c])

    for name, value in err.items():
        print(f"[check] {name:44s} max {value:.3e}", flush=True)
    for name, value in gap.items():
        print(f"[check] {name:44s} mean |diff| {sum(value) / len(value):.3e}", flush=True)
    for name, value in means.items():
        print(f"[check] {name:44s} mean {sum(value) / len(value):.3e}", flush=True)
    print("[check] height above terrain (foot link origin, lowest trunk box corner), quantiles 1 10 50 90 99 %:")
    for c in (True, False):
        print(f"[check]   foot,  sensor contact {c!s:5s}: {quantiles(foot_h[c])}", flush=True)
    for c in (True, False):
        print(f"[check]   trunk, base_contact   {c!s:5s}: {quantiles(trunk_h[c])}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()

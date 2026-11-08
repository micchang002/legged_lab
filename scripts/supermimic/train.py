# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""SuperMimic training on ``h2_track`` (Algorithm A.1): collect -> fit world model -> BPTT policy + critic update.

Port of `supermimic_vibed <https://github.com/zita-ch/supermimic_vibed>`_ ``supermimic/train.py`` (MIT, Chong Zhang),
with the ``h2_track`` environment (Isaac Lab 2, PhysX) as the simulator and its reward, observation and termination as
the analytic heads (:mod:`legged_lab_tasks.supermimic.mdp`). Differences to the reproduction:

- One reference clip, started at a uniform random frame by the environment (no return-based reset sampling).
- The policy sees the ``h2_track`` actor inputs: 10 frames of the one-step proprioception and the reference command
  (reference joint state and anchor orientation) instead of 10 future reference frames.
- Pushes are disabled (they land on the logged next state); the contact-based reward terms are not in the imagined
  reward (see :mod:`legged_lab_tasks.supermimic.mdp`); the termination penalty is, weighted by the soft termination.

Run from the project root; runs are written to ``logs/supermimic/<experiment>/<date_time>/``.
"""

import argparse
import json
import math
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="SuperMimic training on h2_track.")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--iterations", type=int, default=20_000)
parser.add_argument("--buffer_steps", type=int, default=1000)
parser.add_argument("--utd", type=float, default=0.4, help="updates per vectorized simulator step")
parser.add_argument("--horizon", type=int, default=32)
parser.add_argument("--hist", type=int, default=10)
parser.add_argument("--wm_window", type=int, default=8)
parser.add_argument("--wm_batches", type=int, default=10)
parser.add_argument("--wm_batch", type=int, default=2048)
parser.add_argument("--pi_batch", type=int, default=4096)
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--lam", type=float, default=0.95)
parser.add_argument("--action_noise", type=float, default=0.1)
parser.add_argument("--critic_epochs", type=int, default=5)
parser.add_argument("--critic_minibatches", type=int, default=4)
parser.add_argument("--no_critic", action="store_true")
parser.add_argument("--warmup_steps", type=int, default=64, help="sim steps before any update")
parser.add_argument("--wm_only_iters", type=int, default=500, help="world-model-only iterations at the start")
parser.add_argument("--lr_decay_iters", type=int, default=250_000)
parser.add_argument("--ckpt_every", type=int, default=2000)
parser.add_argument("--log_every", type=int, default=50)
parser.add_argument("--clip", type=str, default="flash_step", help="soma-retargeter clip (see h2_track use_clip)")
parser.add_argument("--experiment", type=str, default=None, help="default: h2_track_<clip>")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--resume", type=str, default=None)
parser.add_argument("--amp", type=str, default="bf16", choices=["none", "bf16"], help="autocast dtype for MLP matmuls")
parser.add_argument("--compile", action="store_true", help="torch.compile the rollout, loss and reward functions")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.tensorboard import SummaryWriter  # noqa: E402

import legged_lab_tasks.supermimic.networks as networks  # noqa: E402
from legged_lab_tasks.supermimic.buffer import ReplayBuffer  # noqa: E402
from legged_lab_tasks.supermimic.env import TrackingEnv  # noqa: E402
from legged_lab_tasks.supermimic.mdp import TrackingMDP, unflatten_state  # noqa: E402
from legged_lab_tasks.supermimic.networks import Critic, Policy, WorldModel  # noqa: E402
from legged_lab_tasks.tasks.manager_based.locomotion.h2_track.track_env_cfg import H2TrackFlatEnvCfg, use_clip  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(args.seed)
networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
args.experiment = args.experiment or f"h2_track_{args.clip}"
log_dir = os.path.abspath(os.path.join("logs", "supermimic", args.experiment, time.strftime("%Y-%m-%d_%H-%M-%S")))
os.makedirs(log_dir, exist_ok=True)
json.dump(vars(args), open(os.path.join(log_dir, "args.json"), "w"), indent=2)

env_cfg = H2TrackFlatEnvCfg()
use_clip(env_cfg, args.clip)
env_cfg.scene.num_envs = args.num_envs
env_cfg.seed = args.seed
env_cfg.events.push_robot = None
env = TrackingEnv(env_cfg)
env.reset()
mdp = TrackingMDP(env)
dev = env.device
J, Hh, HZ = mdp.num_joints, args.hist, args.horizon
XI_DIM = env.sim_context().shape[-1]

wm = WorldModel(mdp.inv_dim, J, XI_DIM).to(dev)
pi = Policy(mdp.obs_dim, mdp.goal_dim, J, hist=Hh).to(dev)
with torch.no_grad():
    S_probe, f_probe = unflatten_state(env.robot_state()), env.command.time_steps
    CRITIC_IN = mdp.critic_features(S_probe, f_probe, env.sim_context()).shape[-1]
critic = Critic(CRITIC_IN).to(dev)
opt_wm = torch.optim.Adam(wm.parameters(), lr=args.lr)
opt_pi = torch.optim.Adam(pi.parameters(), lr=args.lr, betas=(0.9, 0.95))
opt_v = torch.optim.Adam(critic.parameters(), lr=args.lr)
start_it, wall_offset, sim_steps = 0, 0.0, 0
if args.resume:
    ck = torch.load(args.resume, map_location=dev)
    wm.load_state_dict(ck["wm"]), pi.load_state_dict(ck["pi"]), critic.load_state_dict(ck["critic"])
    opt_wm.load_state_dict(ck["opt_wm"]), opt_pi.load_state_dict(ck["opt_pi"]), opt_v.load_state_dict(ck["opt_v"])
    start_it, wall_offset, sim_steps = ck["iteration"], ck["wall_time"], ck["sim_steps"]

# per-component floors on the error normalization (pos, rot, lin vel, ang vel, q, qd increments)
ERR_FLOOR = torch.cat((torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2), torch.full((3,), 5e-2),
                       torch.full((J,), 3e-3), torch.full((J,), 5e-2))).to(dev)  # fmt: skip


def _wm_rollout(s, a, xi):
    S = unflatten_state(s[:, 0])
    preds = []
    for j in range(args.wm_window):
        S = wm.step(S, a[:, j], xi[:, j])
        preds.append(S)
    return tuple(torch.stack([P[i] for P in preds], 1) for i in range(6))  # (B, k, ...)


def _wm_err(S_hat, s1, mask):
    std = torch.maximum(wm.out_norm.std(), ERR_FLOOR)
    e = (wm.state_error(S_hat, unflatten_state(s1)) / std) ** 2  # (B, k, D)
    e = e.mean(-1)
    return (e * mask).sum() / s1.shape[0], e[:, -1]


def _imag_step(S, o_hist, f, xi):
    a = pi(o_hist, mdp.add_goal_noise(mdp.goal(S, f)))
    S1 = wm.step(S, a, xi)
    o1 = mdp.add_obs_noise(mdp.obs(S1, a))
    return S1, a, torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)


def _reward_term(S, f, a, a_prev, xi):
    bodies = mdp.bodies(S, xi=xi)
    d = mdp.soft_termination(S, f, bodies=bodies)
    r = mdp.reward(S, f, a, a_prev, bodies=bodies) + mdp.w_termination * mdp.dt * d
    return r, d


def _critic_input(S, f, xi):
    return mdp.critic_features(S, f, xi)


maybe_compile = torch.compile if args.compile else (lambda fn: fn)
wm_rollout = maybe_compile(_wm_rollout)
wm_err = maybe_compile(_wm_err)
imag_step = maybe_compile(_imag_step)
reward_term = maybe_compile(_reward_term)
critic_input_c = maybe_compile(_critic_input)


def lr_at(it: int) -> float:
    if it >= args.lr_decay_iters:
        return args.lr * 0.03
    return args.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * it / args.lr_decay_iters)))


def set_requires_grad(m: nn.Module, flag: bool):
    for p in m.parameters():
        p.requires_grad_(flag)


# ------------------------------------------------------------------------------------------------
def wm_update():
    w = buffer.sample_windows(args.wm_batch, args.wm_window)
    S_hat = wm_rollout(w["s"], w["a"], w["xi"])
    loss, e_last = wm_err(S_hat, w["s1"], w["mask"])
    opt_wm.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
    opt_wm.step()
    m = w["mask"][:, -1]
    return loss.detach() / args.wm_window, (e_last.detach() * m).sum() / m.sum().clamp(min=1)


def sample_valid_starts(B: int):
    """Starts whose rollout, and the critic's frame after it, stay inside the clip."""
    starts, hists, n = [], [], 0
    while n < B:
        s, h = buffer.sample_starts(2 * B, Hh)
        idx = (s["f"] + HZ <= mdp.num_frames - 1).nonzero(as_tuple=False).squeeze(-1)[: B - n]
        starts.append({k: v[idx] for k, v in s.items()}), hists.append({k: v[idx] for k, v in h.items()})
        n += len(idx)
    cat = lambda ds: {k: torch.cat([d[k] for d in ds]) for k in ds[0]}  # noqa: E731
    return cat(starts), cat(hists)


def policy_update():
    s, h = sample_valid_starts(args.pi_batch)
    S = unflatten_state(s["s"])
    xi, f, a_prev = s["xi"], s["f"], s["a_prev"]
    with torch.no_grad():
        o_hist = mdp.obs(unflatten_state(h["s"]), h["a_prev"])
    o_hist = mdp.add_obs_noise(o_hist)
    set_requires_grad(wm, False)
    set_requires_grad(critic, False)
    B = args.pi_batch
    S0, f0 = S, f
    Ss, As, Aps, Fs = [], [], [], []
    for t in range(HZ):
        Aps.append(a_prev), Fs.append(f)  # the step's reward compares its end state with the frame shown before it
        S, a_prev, o_hist = imag_step(S, o_hist, f, xi)
        Ss.append(S), As.append(a_prev)
        f = f + 1
    flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731  (H*B, ...)
    S_all = tuple(flat([St[i] for St in Ss]) for i in range(6))
    xi_all = xi.repeat(HZ, 1)
    r, d = reward_term(S_all, flat(Fs), flat(As), flat(Aps), xi_all)
    r, d = r.view(HZ, B), d.view(HZ, B)
    alive = torch.cumprod(1 - d, 0)  # c_{t+1}
    c_t = torch.cat((torch.ones(1, B, device=dev), alive[:-1]), 0)
    disc = args.gamma ** torch.arange(HZ, device=dev, dtype=torch.float32).unsqueeze(-1)
    J_ = (disc * c_t * r).sum(0)
    c = alive[-1]
    r_sum = (c_t * r).detach().sum(0)
    rews, dones = r.detach(), d.detach()
    if not args.no_critic:
        J_ = J_ + (args.gamma**HZ) * c * critic(_critic_input(S, f, xi))
    loss = -J_.mean()
    opt_pi.zero_grad(set_to_none=True)
    loss.backward()
    gn = nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
    nn.utils.clip_grad_value_(pi.parameters(), 0.1)
    if torch.isfinite(gn):
        opt_pi.step()
    set_requires_grad(wm, True)
    set_requires_grad(critic, True)
    # ---------------- critic: GAE(lambda) targets over the imagined transitions ----------------
    v_loss = torch.zeros(())
    if not args.no_critic:
        with torch.no_grad():
            S_c = tuple(torch.cat((S0[i].unsqueeze(0), torch.stack([St[i].detach() for St in Ss])), 0).flatten(0, 1) for i in range(6))
            f_c = torch.cat((f0.unsqueeze(0), torch.stack(Fs[1:] + [f])), 0).flatten()
            xi_c = xi.repeat(HZ + 1, 1)
            X = critic_input_c(S_c, f_c, xi_c).view(HZ + 1, B, -1)
        critic.norm.update(X)
        with torch.no_grad():
            V = critic(X)
            R = V[-1]
            targets = []
            for t in range(HZ - 1, -1, -1):
                R = rews[t] + args.gamma * (1 - dones[t]) * ((1 - args.lam) * V[t + 1] + args.lam * R)
                targets.append(R)
            targets = torch.stack(targets[::-1])  # (H, B)
        Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
        n = Xf.shape[0]
        mb = n // args.critic_minibatches
        for _ in range(args.critic_epochs):
            perm = torch.randperm(n, device=dev)
            for i in range(args.critic_minibatches):
                idx = perm[i * mb : (i + 1) * mb]
                v_loss = ((critic(Xf[idx]) - Yf[idx]) ** 2).mean()
                opt_v.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt_v.step()
    imag_r = (r_sum / HZ / mdp.max_step_reward).mean()
    return loss.detach(), v_loss.detach(), imag_r, gn.detach(), c.mean().detach()


# ------------------------------------------------------------------------------------------------
buffer = ReplayBuffer(args.buffer_steps, args.num_envs, mdp.state_dim, J, XI_DIM, dev)
obs_hist = torch.zeros(args.num_envs, Hh, mdp.obs_dim, device=dev)


@torch.no_grad()
def collect(n_steps: int, stats: dict):
    global obs_hist, sim_steps
    for _ in range(n_steps):
        s = env.robot_state()
        S = unflatten_state(s)
        f = env.command.time_steps.clone()
        a_prev = env.action_manager.action.clone()
        ep_step = env.episode_length_buf.clone()
        xi = env.sim_context()
        o = mdp.add_obs_noise(mdp.obs(S, a_prev))
        fresh = ep_step == 0
        obs_hist = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(obs_hist), torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), 1))
        g = mdp.add_goal_noise(mdp.goal(S, f))
        pi.obs_norm.update(o)
        pi.goal_norm.update(g)
        a = pi(obs_hist, g)
        a = torch.clamp(a + args.action_noise * torch.randn_like(a), -20, 20)
        _, r_env, term, trunc, extras = env.step(a)
        s1 = env.robot_state()
        if env.terminal_ids is not None:
            s1[env.terminal_ids] = env.terminal_state
        done = term | trunc
        buffer.add({"s": s, "s1": s1, "a": a, "a_prev": a_prev, "xi": xi, "f": f, "ep_step": ep_step, "done": done})
        S1 = unflatten_state(s1)
        wm.in_norm.update(wm.inputs(S, a, xi))
        wm.out_norm.update(wm.targets(S, S1))
        sim_steps += args.num_envs
        stats["sim_reward"].append(r_env.mean())
        stats["sim_track_reward"].append(mdp.reward(S1, f, a, a_prev, xi=xi).mean() / mdp.max_step_reward)
        if done.any():
            stats["ep_len"].append((ep_step[done] + 1).float().mean())
            for k, v in extras.get("log", {}).items():
                stats["log"].setdefault(k, []).append(float(v))


stats = {"sim_reward": [], "sim_track_reward": [], "ep_len": [], "log": {}}
collect(max(args.warmup_steps, args.wm_window), stats)
writer = SummaryWriter(log_dir)
print(f"[supermimic] logging to {log_dir}", flush=True)
t_start = time.time() - wall_offset
t_log = time.time()
step_acc = 0.0
agg = {"wm": [], "wm8": [], "pi": [], "v": [], "ir": [], "gn": [], "surv": []}
mean = lambda x: float(sum(float(v) for v in x) / max(len(x), 1))  # noqa: E731
for it in range(start_it, args.iterations):
    lr = lr_at(it)
    for o in (opt_wm, opt_pi, opt_v):
        for gparam in o.param_groups:
            gparam["lr"] = lr
    step_acc += 1.0 / args.utd
    n = int(step_acc)
    step_acc -= n
    collect(n, stats)
    for _ in range(args.wm_batches):
        l, e8 = wm_update()
    agg["wm"].append(l), agg["wm8"].append(e8)
    if it >= args.wm_only_iters:
        pl, vl, ir, gn, surv = policy_update()
        agg["pi"].append(pl), agg["v"].append(vl), agg["ir"].append(ir), agg["gn"].append(gn), agg["surv"].append(surv)
    if (it + 1) % args.log_every == 0:
        ips = args.log_every / (time.time() - t_log)
        t_log = time.time()
        wall_h = (time.time() - t_start) / 3600
        scalars = {
            "Loss/world_model": mean(agg["wm"]), "Loss/world_model_err8": mean(agg["wm8"]), "Loss/policy": mean(agg["pi"]),
            "Loss/value": mean(agg["v"]), "Policy/imagined_reward": mean(agg["ir"]), "Policy/grad_norm": mean(agg["gn"]),
            "Policy/imagined_survival": mean(agg["surv"]), "Train/sim_reward": mean(stats["sim_reward"]),
            "Train/sim_tracking_reward": mean(stats["sim_track_reward"]), "Train/mean_episode_length": mean(stats["ep_len"]),
            "Perf/iterations_per_s": ips, "Perf/wall_hours": wall_h, "Perf/sim_steps": sim_steps, "Loss/learning_rate": lr,
            **{k: sum(v) / len(v) for k, v in stats["log"].items()},
        }  # fmt: skip
        for k, v in scalars.items():
            writer.add_scalar(k, v, it + 1)
        end = scalars.get("Episode_Termination/motion_end", float("nan"))
        print(f"it {it + 1} | {wall_h:.3f} h | wm {scalars['Loss/world_model']:.4f} e8 {scalars['Loss/world_model_err8']:.4f} "
              f"| pi {scalars['Loss/policy']:.3f} v {scalars['Loss/value']:.4f} imag_r {scalars['Policy/imagined_reward']:.3f} "
              f"surv {scalars['Policy/imagined_survival']:.3f} | sim_track_r {scalars['Train/sim_tracking_reward']:.3f} "
              f"ep_len {scalars['Train/mean_episode_length']:.1f} motion_end {end:.3f} | {ips:.2f} it/s", flush=True)  # fmt: skip
        stats = {"sim_reward": [], "sim_track_reward": [], "ep_len": [], "log": {}}
        agg = {k: [] for k in agg}
    if (it + 1) % args.ckpt_every == 0 or it + 1 == args.iterations:
        ck = {"wm": wm.state_dict(), "pi": pi.state_dict(), "critic": critic.state_dict(), "opt_wm": opt_wm.state_dict(),
              "opt_pi": opt_pi.state_dict(), "opt_v": opt_v.state_dict(), "iteration": it + 1,
              "wall_time": time.time() - t_start, "sim_steps": sim_steps, "args": vars(args),
              "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
        last = os.path.join(log_dir, "last.pt")
        torch.save(ck, last + ".tmp")
        os.replace(last + ".tmp", last)
        small = {k: ck[k] for k in ("pi", "wm", "iteration", "wall_time", "sim_steps", "args", "saved_at")}
        path = os.path.join(log_dir, f"ckpt_{it + 1:06d}.pt")
        torch.save(small, path + ".tmp")
        os.replace(path + ".tmp", path)

writer.close()
env.close()
simulation_app.close()

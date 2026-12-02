# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""SuperMimic style locomotion training: rough-terrain velocity tracking with an AMP style reward, on the A1
(``a1_parkour``) or the H2 (``h2_him``, wmp_go1 terrain). Collect -> fit world model, HIM estimator and discriminator
-> BPTT policy + critic update.

The trainer of ``train_a1_him.py`` (the ``a1_him_amp`` runs) with the robot chosen by ``--robot``
(:mod:`legged_lab_tasks.supermimic.robots`): its SuperMimic environment as the simulator, and its reward, observation
and termination as the analytic heads. As in ``train_a1_him.py``:

- The policy is :class:`~legged_lab_tasks.supermimic.locomotion.HIMPolicy` (the HIM estimator on 10 observations, and
  an MLP on the current observation, the estimate and the height scan) and the critic a 512-256-128 MLP.
- The world model's context is the sim context, the previous action and the height scan of the state. The A1's action
  latency applies the previous action for the first 0 or 1 physics steps; the H2 has no latency and gets it as well,
  for the same network.
- The world model also predicts the environment's ``base_contact`` termination
  (:class:`~legged_lab_tasks.supermimic.a1_locomotion.A1WorldModel`, which has nothing A1-specific): a head trained by
  binary cross-entropy on the logged flags in the same 8-step rollouts as the state, on detached predicted states so
  that it does not change the dynamics. An imagined step survives only if neither the analytic terminations nor the
  head end it: ``1 - d = (1 - d_analytic) (1 - p_contact)``. ``Contact/*`` logs the head's (at p > 0.5) and the
  analytic rule's recall and false-alarm rate on the real transitions.
- AMP (``--amp_coef`` > 0): the discriminator of the robot's PPO task (A1: :class:`~legged_lab_tasks.amp.WMPAMP` on
  WMP's clips; H2: :class:`~legged_lab_tasks.amp.ConditionalAMP` on the H2 clips, conditioned on the motion class of
  each robot's terrain), trained on the real transitions only, at the PPO tasks' rate per collected transition (20
  steps per 24 x 4096 transitions) but with its own Adam optimizer (``--amp_lr``), and frozen in the policy update.
  There the style reward of each imagined transition, the PPO tasks' ``coef * dt * max(0, 1 - 0.25 (d - 1)^2)`` for
  the score ``d``, is differentiated through the world model (it has no gradient below ``d = -1``).

The termination penalty of the heads (``w_termination``: A1 none, H2 ``termination_penalty``) is charged on the soft
termination ``d`` of each imagined step, as in ``train_h2_him.py``, which now includes the base-contact head.

Run from the project root; runs are written to ``logs/supermimic/<experiment>/<date_time>/``.
"""

import argparse
import json
import math
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="SuperMimic style locomotion training.")
parser.add_argument("--robot", type=str, required=True, choices=["a1", "h2"])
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
parser.add_argument("--est_batch", type=int, default=4096)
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
parser.add_argument("--experiment", type=str, default=None, help="default: <robot>_style_loco")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--resume", type=str, default=None)
parser.add_argument("--amp", type=str, default="bf16", choices=["none", "bf16"], help="autocast dtype for MLP matmuls")
parser.add_argument("--compile", action="store_true", help="torch.compile the rollout and loss functions")
parser.add_argument("--amp_coef", type=float, default=0.0, help="AMP style reward weight (per second); 0 disables AMP")
parser.add_argument("--amp_lr", type=float, default=1e-4)
parser.add_argument("--amp_batch", type=int, default=None, help="discriminator batch; default: the PPO task's")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.tensorboard import SummaryWriter  # noqa: E402

import legged_lab_tasks.supermimic.networks as networks  # noqa: E402
from legged_lab_tasks.supermimic.a1_locomotion import A1WorldModel  # noqa: E402
from legged_lab_tasks.supermimic.buffer import ReplayBuffer  # noqa: E402
from legged_lab_tasks.supermimic.locomotion import HIMPolicy  # noqa: E402
from legged_lab_tasks.supermimic.mdp import unflatten_state  # noqa: E402
from legged_lab_tasks.supermimic.networks import Critic  # noqa: E402
from legged_lab_tasks.supermimic.robots import ROBOTS  # noqa: E402

robot = ROBOTS[args.robot]
args.experiment = args.experiment or f"{args.robot}_style_loco"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(args.seed)
networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
log_dir = os.path.abspath(os.path.join("logs", "supermimic", args.experiment, time.strftime("%Y-%m-%d_%H-%M-%S")))
os.makedirs(log_dir, exist_ok=True)
with open(os.path.join(log_dir, "args.json"), "w") as f:
    json.dump(vars(args), f, indent=2)

env_cfg = robot.env_cfg()
env_cfg.scene.num_envs = args.num_envs
env_cfg.seed = args.seed
env = robot.env(env_cfg)
env.reset()
mdp = robot.mdp(env)
dev = env.device
J, Hh, HZ = mdp.num_joints, args.hist, args.horizon
XI_DIM = env.sim_context().shape[-1]
NUM_FEET = mdp.num_feet

wm = A1WorldModel(J, XI_DIM + J + mdp.scan_dim).to(dev)
pi = HIMPolicy(mdp.obs_dim, mdp.scan_dim, J, hist=Hh).to(dev)
with torch.no_grad():
    S_probe = unflatten_state(env.robot_state())
    CRITIC_IN = mdp.critic_features(S_probe, env.command_state()[0], mdp.scan(S_probe), env.sim_context(),
                                    env.foot_times()).shape[-1]  # fmt: skip
critic = Critic(CRITIC_IN, hidden=(512, 256, 128)).to(dev)
opt_wm = torch.optim.Adam(wm.parameters(), lr=args.lr)
opt_pi = torch.optim.Adam(pi.actor_parameters(), lr=args.lr, betas=(0.9, 0.95))
opt_v = torch.optim.Adam(critic.parameters(), lr=args.lr)
# both PPO tasks take a discriminator step on each of their 5 epochs x 4 minibatches per rollout (24 steps x 4096 envs)
AMP_UPDATES_PER_TRANSITION = 5 * 4 / (24 * 4096)
amp_disc = None
if args.amp_coef > 0:
    amp_disc = robot.make_discriminator(env_cfg, dev, mdp.dt, args.amp_coef, args.amp_lr, args.amp_batch)
AMP_CLASS = robot.amp_class(env)  # motion class of each robot (N,); terrain columns are fixed
CLASS_NAMES = amp_disc.class_names if amp_disc is not None and robot.conditional_amp else []
start_it, wall_offset, sim_steps = 0, 0.0, 0
if args.resume:
    ck = torch.load(args.resume, map_location=dev)
    wm.load_state_dict(ck["wm"]), pi.load_state_dict(ck["pi"]), critic.load_state_dict(ck["critic"])
    opt_wm.load_state_dict(ck["opt_wm"]), opt_pi.load_state_dict(ck["opt_pi"]), opt_v.load_state_dict(ck["opt_v"])
    pi.estimator.optimizer.load_state_dict(ck["opt_est"])
    start_it, wall_offset, sim_steps = ck["iteration"], ck["wall_time"], ck["sim_steps"]
    if amp_disc is not None:
        amp_disc.load_state_dict(ck["amp"])

# per-component floors on the error normalization (pos, rot, lin vel, ang vel, q, qd increments)
ERR_FLOOR = torch.cat((torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2), torch.full((3,), 5e-2),
                       torch.full((J,), 3e-3), torch.full((J,), 5e-2))).to(dev)  # fmt: skip
START_KEYS = ("s", "a_prev", "a_prev2", "xi", "cmd", "heading", "heading_env", "times", "amp_class")
HIST_KEYS = ("s", "a_prev", "cmd")


def wm_context(xi, a_prev, S):
    return torch.cat((xi, a_prev, mdp.scan(S)), -1)


def _wm_rollout(s, a, a_prev0, xi):
    S = unflatten_state(s[:, 0])
    a_prev = a_prev0
    preds, logits = [], []
    for j in range(args.wm_window):
        ctx = wm_context(xi[:, j], a_prev, S)
        # the contact head sees the predicted state but does not train the dynamics through it
        logits.append(wm.contact_logit(tuple(x.detach() for x in S), a[:, j], ctx.detach()))
        S = wm.step(S, a[:, j], ctx)
        a_prev = a[:, j]
        preds.append(S)
    return tuple(torch.stack([P[i] for P in preds], 1) for i in range(6)), torch.stack(logits, 1)  # (B, k, ...)


def _wm_err(S_hat, s1, mask):
    std = torch.maximum(wm.out_norm.std(), ERR_FLOOR)
    e = (wm.state_error(S_hat, unflatten_state(s1)) / std) ** 2  # (B, k, D)
    e = e.mean(-1)
    return (e * mask).sum() / s1.shape[0], e[:, -1]


def amp_pair(S, bodies, S1, bodies1):
    return torch.cat((mdp.amp_features(S, bodies), mdp.amp_features(S1, bodies1)), -1)


def style_reward(pair, cls):
    """Differentiable AMP style reward (multiplied by dt) of transitions of robots of motion class ``cls``; see the
    module docstring. Only a conditional discriminator reads ``cls``."""
    x = amp_disc.normalized(pair)
    score = (amp_disc._score(x, cls) if robot.conditional_amp else amp_disc.net(x)).squeeze(-1)
    return args.amp_coef * mdp.dt * (1 - 0.25 * (score - 1) ** 2).clamp(min=0)


def _imag_step(S, bodies, o_hist, a_prev, a_prev2, cmd, times, xi, cls, cmd_raw, heading, heading_env):
    scan = mdp.scan(S)
    a = pi(o_hist, mdp.add_scan_noise(scan))
    ctx = wm_context(xi, a_prev, S)
    S1 = wm.step(S, a, ctx)
    bodies1 = mdp.bodies(S1, xi)
    # the step is survived only if neither the analytic terminations nor the base-contact head end it
    d = 1 - (1 - mdp.soft_termination(S1, bodies1)) * (1 - torch.sigmoid(wm.contact_logit(S, a, ctx)))
    r = mdp.reward(S, S1, cmd, a, a_prev, a_prev2, xi, times, bodies, bodies1) + mdp.w_termination * mdp.dt * d
    if amp_disc is not None:
        r = r + style_reward(amp_pair(S, bodies, S1, bodies1), cls)
    times1 = mdp.foot_times(times, bodies1)
    cmd1 = mdp.command(S1, cmd_raw, heading, heading_env)
    o1 = mdp.add_obs_noise(mdp.obs(S1, a, cmd1))
    return S1, bodies1, a, a_prev, cmd1, times1, torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1), r, d


maybe_compile = torch.compile if args.compile else (lambda fn: fn)
wm_rollout = maybe_compile(_wm_rollout)
wm_err = maybe_compile(_wm_err)
imag_step = maybe_compile(_imag_step)


def lr_at(it: int) -> float:
    if it >= args.lr_decay_iters:
        return args.lr * 0.03
    return args.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * it / args.lr_decay_iters)))


def set_requires_grad(m: nn.Module, flag: bool):
    for p in m.parameters():
        p.requires_grad_(flag)


# ------------------------------------------------------------------------------------------------
def wm_update():
    w = buffer.sample_windows(args.wm_batch, args.wm_window, keys=("s", "s1", "a", "a_prev", "xi", "base_contact"))
    S_hat, logits = wm_rollout(w["s"], w["a"], w["a_prev"][:, 0], w["xi"])
    loss, e_last = wm_err(S_hat, w["s1"], w["mask"])
    bce = nn.functional.binary_cross_entropy_with_logits(logits, w["base_contact"].float(), reduction="none")
    contact_loss = (bce * w["mask"]).sum() / args.wm_batch
    opt_wm.zero_grad(set_to_none=True)
    (loss + contact_loss).backward()
    nn.utils.clip_grad_norm_(wm.net.parameters(), 1.0)
    nn.utils.clip_grad_norm_(wm.contact_head.parameters(), 1.0)
    opt_wm.step()
    m = w["mask"][:, -1]
    return (loss.detach() / args.wm_window, (e_last.detach() * m).sum() / m.sum().clamp(min=1),
            contact_loss.detach() / args.wm_window)  # fmt: skip


def estimator_update():
    """HIM estimator step on logged transitions: history at t -> base velocity and one-step observation at t + 1."""
    s, h = buffer.sample_starts(args.est_batch, Hh, keys=("s1", "a", "cmd", "heading", "heading_env", "xi"),
                                hist_keys=HIST_KEYS)  # fmt: skip
    with torch.no_grad():
        o_hist = mdp.add_obs_noise(mdp.obs(unflatten_state(h["s"]), h["a_prev"], h["cmd"]))
        S1 = unflatten_state(s["s1"])
        cmd1 = mdp.command(S1, s["cmd"], s["heading"], s["heading_env"])
        target = torch.cat((mdp.base_lin_vel(S1, mdp.bodies(S1, s["xi"])), mdp.obs(S1, s["a"], cmd1)), -1)
    return pi.estimator.update(o_hist.flatten(1), target)


def amp_update(n_updates: int) -> list[dict]:
    """Add the real transitions of the last collection to the discriminator's replay, then take ``n_updates``
    discriminator steps on replay batches against the clips."""
    pairs = torch.cat(amp_pairs)
    if robot.conditional_amp:
        amp_disc.store_transitions(pairs, AMP_CLASS.repeat(len(amp_pairs)))
    else:
        amp_disc.store_transitions(pairs)
    amp_pairs.clear()
    metrics = []
    for _ in range(n_updates):
        loss, m = amp_disc.compute_loss()
        amp_disc.optimizer.zero_grad()
        loss.backward()
        amp_disc.optimizer.step()
        metrics.append(m)
    return metrics


def policy_update():
    s, h = buffer.sample_starts(args.pi_batch, Hh, keys=START_KEYS, hist_keys=HIST_KEYS)
    S = unflatten_state(s["s"])
    xi, a_prev, a_prev2, times, cls = s["xi"], s["a_prev"], s["a_prev2"], s["times"], s["amp_class"]
    cs = (s["cmd"], s["heading"], s["heading_env"])
    cmd = mdp.command(S, *cs)
    bodies = mdp.bodies(S, xi)
    with torch.no_grad():
        o_hist = mdp.obs(unflatten_state(h["s"]), h["a_prev"], h["cmd"])
    o_hist = mdp.add_obs_noise(o_hist)
    set_requires_grad(wm, False)
    set_requires_grad(critic, False)
    set_requires_grad(pi.estimator, False)
    if amp_disc is not None:
        set_requires_grad(amp_disc.net, False)
    B = args.pi_batch
    rs, ds, Xs = [], [], []
    for t in range(HZ):
        with torch.no_grad():
            Xs.append(mdp.critic_features(tuple(x.detach() for x in S), cmd.detach(), mdp.scan(S), xi, times.detach()))
        S, bodies, a_prev, a_prev2, cmd, times, o_hist, r, d = imag_step(S, bodies, o_hist, a_prev, a_prev2, cmd,
                                                                         times, xi, cls, *cs)  # fmt: skip
        rs.append(r), ds.append(d)
    r, d = torch.stack(rs), torch.stack(ds)  # (H, B)
    alive = torch.cumprod(1 - d, 0)  # c_{t+1}
    c_t = torch.cat((torch.ones(1, B, device=dev), alive[:-1]), 0)
    disc = args.gamma ** torch.arange(HZ, device=dev, dtype=torch.float32).unsqueeze(-1)
    J_ = (disc * c_t * r).sum(0)
    c = alive[-1]
    r_sum = (c_t * r).detach().sum(0)
    rews, dones = r.detach(), d.detach()
    X_last = mdp.critic_features(S, cmd, mdp.scan(S), xi, times)
    if not args.no_critic:
        J_ = J_ + (args.gamma**HZ) * c * critic(X_last)
    loss = -J_.mean()
    opt_pi.zero_grad(set_to_none=True)
    loss.backward()
    gn = nn.utils.clip_grad_norm_(pi.actor_parameters(), 1.0)
    nn.utils.clip_grad_value_(pi.actor_parameters(), 0.1)
    if torch.isfinite(gn):
        opt_pi.step()
    set_requires_grad(wm, True)
    set_requires_grad(critic, True)
    set_requires_grad(pi.estimator, True)
    if amp_disc is not None:
        set_requires_grad(amp_disc.net, True)
    # ---------------- critic: GAE(lambda) targets over the imagined transitions ----------------
    v_loss = torch.zeros(())
    if not args.no_critic:
        X = torch.stack(Xs + [X_last.detach()])  # (H + 1, B, D)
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
    imag_r = (r_sum / HZ / mdp.dt).mean()
    return loss.detach(), v_loss.detach(), imag_r, gn.detach(), c.mean().detach()


# ------------------------------------------------------------------------------------------------
EXTRA_FIELDS = {
    "a_prev2": (J, torch.float32),
    "cmd": (3, torch.float32),
    "heading": ((), torch.float32),
    "heading_env": ((), torch.bool),
    "times": ((NUM_FEET, 2), torch.float32),
    "base_contact": ((), torch.bool),
    "amp_class": ((), torch.long),
}
buffer = ReplayBuffer(args.buffer_steps, args.num_envs, mdp.state_dim, J, XI_DIM, dev, extra_fields=EXTRA_FIELDS)
obs_hist = torch.zeros(args.num_envs, Hh, mdp.obs_dim, device=dev)
amp_pairs = []  # real AMP transitions since the last discriminator update, one (N, ...) tensor per step


def new_stats() -> dict:
    return {"sim_reward": [], "model_reward": [], "style_reward": [], "ep_len": [], "log": {},
            "contact": torch.zeros(6, device=dev),
            "style_class": torch.zeros(2, max(len(CLASS_NAMES), 1), device=dev)}  # fmt: skip


@torch.no_grad()
def collect(n_steps: int, stats: dict):
    global obs_hist, sim_steps
    for _ in range(n_steps):
        s = env.robot_state()
        S = unflatten_state(s)
        cmd, heading, heading_env = env.command_state()
        times = env.foot_times()
        a_prev = env.action_manager.action.clone()
        a_prev2 = env.action_manager.prev_action.clone()
        ep_step = env.episode_length_buf.clone()
        xi = env.sim_context()
        o = mdp.add_obs_noise(mdp.obs(S, a_prev, cmd))
        fresh = ep_step == 0
        obs_hist = torch.where(
            fresh[:, None, None], o.unsqueeze(1).expand_as(obs_hist), torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), 1)
        )
        scan = mdp.scan(S)
        h = mdp.add_scan_noise(scan)
        pi.obs_norm.update(o)
        pi.scan_norm.update(h)
        a = pi(obs_hist, h)
        a = torch.clamp(a + args.action_noise * torch.randn_like(a), -20, 20)
        _, r_env, term, trunc, extras = env.step(a)
        base_contact = env.termination_manager.get_term("base_contact")
        s1 = env.robot_state()
        if env.terminal_ids is not None:
            s1[env.terminal_ids] = env.terminal_state
        done = term | trunc
        buffer.add({"s": s, "s1": s1, "a": a, "a_prev": a_prev, "a_prev2": a_prev2, "xi": xi, "ep_step": ep_step,
                    "done": done, "cmd": cmd, "heading": heading, "heading_env": heading_env, "times": times,
                    "base_contact": base_contact, "amp_class": AMP_CLASS})  # fmt: skip
        S1 = unflatten_state(s1)
        ctx = wm_context(xi, a_prev, S)
        wm.in_norm.update(wm.inputs(S, a, ctx))
        wm.out_norm.update(wm.targets(S, S1))
        sim_steps += args.num_envs
        stats["sim_reward"].append(r_env.mean() / mdp.dt)
        bodies, bodies1 = mdp.bodies(S, xi), mdp.bodies(S1, xi)
        rule_done, rule_terms = mdp.termination(S1, bodies1, terms=True)
        r_model = mdp.reward(S, S1, cmd, a, a_prev, a_prev2, xi, times, bodies, bodies1)
        r_model += mdp.w_termination * mdp.dt * rule_done.float()
        stats["model_reward"].append(r_model.mean() / mdp.dt)
        # the base-contact head (p > 0.5) and the analytic rule against the env's flag
        head = torch.sigmoid(wm.contact_logit(S, a, ctx)) > 0.5
        rule = rule_terms["base_contact"]
        pos, neg = base_contact, ~base_contact
        stats["contact"] += torch.stack(((head & pos).sum(), (rule & pos).sum(), pos.sum(),
                                         (head & neg).sum(), (rule & neg).sum(), neg.sum())).float()  # fmt: skip
        if amp_disc is not None:
            pair = amp_pair(S, bodies, S1, bodies1)
            amp_pairs.append(pair)
            style = style_reward(pair, AMP_CLASS)
            stats["style_reward"].append(style.mean() / mdp.dt)
            if CLASS_NAMES:
                stats["style_class"][0].index_add_(0, AMP_CLASS, style / mdp.dt)
                stats["style_class"][1].index_add_(0, AMP_CLASS, torch.ones_like(style))
        if done.any():
            stats["ep_len"].append((ep_step[done] + 1).float().mean())
            for k, v in extras.get("log", {}).items():
                stats["log"].setdefault(k, []).append(float(v))


stats = new_stats()
collect(max(args.warmup_steps, args.wm_window, Hh), stats)
writer = SummaryWriter(log_dir)
print(f"[supermimic] {args.robot}: logging to {log_dir}", flush=True)
t_start = time.time() - wall_offset
t_log = time.time()
step_acc = 0.0
amp_acc = 0.0
agg = {"wm": [], "wm8": [], "contact": [], "est": [], "bt": [], "pi": [], "v": [], "ir": [], "gn": [], "surv": [],
       "disc": [], "gp": []}  # fmt: skip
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
        wm_loss, e8, lc = wm_update()
    agg["wm"].append(wm_loss), agg["wm8"].append(e8), agg["contact"].append(lc)
    est, bt = estimator_update()
    agg["est"].append(est), agg["bt"].append(bt)
    if amp_disc is not None:
        amp_acc += n * args.num_envs * AMP_UPDATES_PER_TRANSITION
        n_amp = int(amp_acc)
        amp_acc -= n_amp
        for m in amp_update(n_amp):
            agg["disc"].append(m["amp_discriminator"]), agg["gp"].append(m["amp_gradient_penalty"])
    if it >= args.wm_only_iters:
        pl, vl, ir, gn, surv = policy_update()
        agg["pi"].append(pl), agg["v"].append(vl), agg["ir"].append(ir), agg["gn"].append(gn), agg["surv"].append(surv)
    if (it + 1) % args.log_every == 0:
        ips = args.log_every / (time.time() - t_log)
        t_log = time.time()
        wall_h = (time.time() - t_start) / 3600
        scalars = {
            "Loss/world_model": mean(agg["wm"]), "Loss/world_model_err8": mean(agg["wm8"]),
            "Loss/estimation": mean(agg["est"]), "Loss/barlow_twins": mean(agg["bt"]),
            "Loss/policy": mean(agg["pi"]), "Loss/value": mean(agg["v"]), "Loss/learning_rate": lr,
            "Policy/imagined_reward": mean(agg["ir"]), "Policy/grad_norm": mean(agg["gn"]),
            "Policy/imagined_survival": mean(agg["surv"]),
            "Train/sim_reward": mean(stats["sim_reward"]), "Train/model_reward": mean(stats["model_reward"]),
            "Train/mean_episode_length": mean(stats["ep_len"]),
            "Perf/iterations_per_s": ips, "Perf/wall_hours": wall_h, "Perf/sim_steps": sim_steps,
            **{k: sum(v) / len(v) for k, v in stats["log"].items()},
        }  # fmt: skip
        if amp_disc is not None:
            scalars.update({"Train/style_reward": mean(stats["style_reward"]),
                            "Loss/amp_discriminator": mean(agg["disc"]),
                            "Loss/amp_gradient_penalty": mean(agg["gp"])})  # fmt: skip
            style_sum, count = stats["style_class"].tolist()
            scalars.update({f"Train/style_reward_{name}": style_sum[i] / count[i]
                            for i, name in enumerate(CLASS_NAMES) if count[i] > 0})  # fmt: skip
        n_hit = stats["contact"].tolist()  # head / rule hits on contacts, contacts, head / rule hits on the rest, rest
        scalars.update({"Loss/contact": mean(agg["contact"]),
                        "Contact/head_recall": n_hit[0] / max(n_hit[2], 1),
                        "Contact/rule_recall": n_hit[1] / max(n_hit[2], 1),
                        "Contact/head_false_alarm": n_hit[3] / max(n_hit[5], 1),
                        "Contact/rule_false_alarm": n_hit[4] / max(n_hit[5], 1)})  # fmt: skip
        for k, v in scalars.items():
            writer.add_scalar(k, v, it + 1)
        level = scalars.get("Curriculum/terrain_levels", float("nan"))
        print(f"it {it + 1} | {wall_h:.3f} h | wm {scalars['Loss/world_model']:.4f} "
              f"e8 {scalars['Loss/world_model_err8']:.4f} est {scalars['Loss/estimation']:.4f} "
              f"| pi {scalars['Loss/policy']:.3f} v {scalars['Loss/value']:.4f} "
              f"imag_r {scalars['Policy/imagined_reward']:.3f} surv {scalars['Policy/imagined_survival']:.3f} "
              f"| sim_r {scalars['Train/sim_reward']:.3f} model_r {scalars['Train/model_reward']:.3f} "
              f"ep_len {scalars['Train/mean_episode_length']:.1f} level {level:.2f} | {ips:.2f} it/s"
              + (f" | style_r {scalars['Train/style_reward']:.3f} disc {scalars['Loss/amp_discriminator']:.3f}"
                 if amp_disc is not None else ""), flush=True)  # fmt: skip
        stats = new_stats()
        agg = {k: [] for k in agg}
    if (it + 1) % args.ckpt_every == 0 or it + 1 == args.iterations:
        ck = {"wm": wm.state_dict(), "pi": pi.state_dict(), "critic": critic.state_dict(),
              "opt_wm": opt_wm.state_dict(), "opt_pi": opt_pi.state_dict(), "opt_v": opt_v.state_dict(),
              "opt_est": pi.estimator.optimizer.state_dict(), "iteration": it + 1,
              "wall_time": time.time() - t_start, "sim_steps": sim_steps, "args": vars(args),
              "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
        if amp_disc is not None:
            ck["amp"] = amp_disc.state_dict()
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

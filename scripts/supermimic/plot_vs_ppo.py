# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Plot a SuperMimic run of ``h2_track`` against a PPO run of the same task.

Against simulator steps: the share of episodes that complete the clip,
the tracked-body position error, and the tracking reward (the sum of the environment's tracking terms per episode);
the fourth panel is the tracking reward against wall-clock time. Reads the TensorBoard event files; the PPO curves are averaged
over windows of 50 iterations, as the SuperMimic run logs them.

    python scripts/supermimic/plot_vs_ppo.py --supermimic logs/supermimic/h2_track_flash_step/<run> \
        --ppo logs/rsl_rl/h2_track_flash_step/<run>
"""

import argparse
import os

import matplotlib
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, PercentFormatter  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--supermimic", required=True, help="SuperMimic run directory")
parser.add_argument("--ppo", required=True, help="PPO (rsl_rl) run directory")
parser.add_argument("--ppo_steps_per_iteration", type=int, default=24 * 4096, help="num_steps_per_env * num_envs")
parser.add_argument("--out", default=None, help="output PNG (default: <supermimic run>/vs_ppo.png)")
args = parser.parse_args()

SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = {"SuperMimic": "#2a78d6", "PPO": "#eb6834"}  # categorical slots 1 and 2
TRACKING_TERMS = ["motion_global_anchor_pos", "motion_global_anchor_ori", "motion_body_pos", "motion_body_ori",
                  "motion_body_lin_vel", "motion_body_ang_vel", "motion_joint_pos"]  # fmt: skip
ROWS = (
    (["Episode_Termination/motion_end"], "Clips completed", True),
    (["Metrics/motion/error_body_pos"], "Body position error (m)", False),
    ([f"Episode_Reward/{t}" for t in TRACKING_TERMS], "Tracking reward", False),
)
"""(summed tags, y label, percent axis)."""


def series(run_dir: str, tag: str):
    ea = EventAccumulator(run_dir, size_guidance={"scalars": 0})
    ea.Reload()
    events = ea.Scalars(tag)
    return np.array([e.step for e in events]), np.array([e.wall_time for e in events]), np.array([e.value for e in events])


def window_mean(x: np.ndarray, n: int = 50) -> np.ndarray:
    k = len(x) // n
    return x[: k * n].reshape(k, n).mean(1)


def summed(run_dir: str, tags: list[str]):
    step, wall, value = series(run_dir, tags[0])
    for tag in tags[1:]:
        value = value + series(run_dir, tag)[2]
    return step, wall, value


def curves(tags: list[str]) -> dict:
    """``{run: (wall hours, sim steps, value)}``."""
    step, _, value = summed(args.supermimic, tags)
    hours = dict(zip(*series(args.supermimic, "Perf/wall_hours")[::2]))
    sim = dict(zip(*series(args.supermimic, "Perf/sim_steps")[::2]))
    out = {"SuperMimic": (np.array([hours[s] for s in step]), np.array([sim[s] for s in step]), value)}
    step, wall, value = summed(args.ppo, tags)
    hours = (wall - wall[0]) / 3600
    out["PPO"] = (window_mean(hours), window_mean((step + 1.0) * args.ppo_steps_per_iteration), window_mean(value))
    return out


def compact(x, _pos=None) -> str:
    for scale, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if x >= scale:
            return f"{x / scale:g}{suffix}"
    return f"{x:g}"


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), facecolor=SURFACE)
    panels = [(ROWS[0], "steps"), (ROWS[1], "steps"), (ROWS[2], "steps"), (ROWS[2], "hours")]
    for ax, ((tags, ylabel, percent), x_kind) in zip(axes.flat, panels):
        data = curves(tags)
        for name, (hours, steps, value) in data.items():
            ax.plot(steps if x_kind == "steps" else hours, value, color=SERIES[name], lw=2.5, solid_capstyle="round",
                    label=name)  # fmt: skip
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, lw=1, ls="-")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=14, length=0, pad=8)
        ax.set_ylabel(ylabel, color=INK_2, fontsize=16)
        if percent:
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        if x_kind == "steps":
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(base=10))
            ax.xaxis.set_major_formatter(FuncFormatter(compact))
            ax.xaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))
            ax.set_xlabel("Simulator steps", color=INK_2, fontsize=16)
        else:  # the stretch where both runs still move
            ax.set_xlim(0, max(0.5, 1.5 * data["SuperMimic"][0][-1]))
            ax.set_xlabel("Wall-clock time (h)", color=INK_2, fontsize=16)

    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False, fontsize=15,
               labelcolor=INK_2, bbox_to_anchor=(0.99, 0.995))  # fmt: skip
    fig.text(0.01, 0.965, "SuperMimic vs PPO", fontsize=20, color=INK, weight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=3, h_pad=2.5)
    out = args.out or os.path.join(args.supermimic, "vs_ppo.png")
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"[plot] wrote {out}")


if __name__ == "__main__":
    main()

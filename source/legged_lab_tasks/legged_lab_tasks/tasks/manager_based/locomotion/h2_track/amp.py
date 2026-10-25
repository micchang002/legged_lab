# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Joint sets and reference clips of the H2 motion-tracking task.

The tracking policy controls 21 joints: the legs, the 3-DOF waist and shoulder-pitch/roll + elbow. The head, shoulder
yaw and wrists are locked at 0, and are zeroed in the tracking reference (``scripts/tools/h2_csv_to_npz.py``).

The AMP style reward reuses the H2 HIM CSV motion library and class-conditioned discriminator (``h2_him/amp.py``) with
a single class, over the 21 actioned joints (``obs_dim = 2 * 21 + 6 = 48``). AMP reads the raw CSV: its features (joint
angles, root-frame velocities) do not depend on the canonicalization or the ground offset of the tracking reference.
"""

from legged_lab_tasks.data import DATA_DIR

TRACK_ACTION_JOINTS = [
    *(f"{side}_{joint}_joint" for side in ("left", "right") for joint in (
        "hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll",
    )),
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    *(f"{side}_{joint}_joint" for side in ("left", "right") for joint in ("shoulder_pitch", "shoulder_roll", "elbow")),
]
"""The 21 joints the policy controls, in action / observation / AMP order."""

TRACK_LOCKED_JOINTS = ["head_.*_joint", ".*_shoulder_yaw_joint", ".*_wrist_.*_joint"]
"""Joints locked at 0 (regex), in the environment and in the tracking reference."""

TRACK_MOTION_DIR = str(DATA_DIR / "motions" / "h2_retarget")
TRACK_MOTION_NAME = "flash_step"
TRACK_MOTION_NPZ = f"{TRACK_MOTION_DIR}/{TRACK_MOTION_NAME}.npz"
"""Tracking reference made from the CSV by ``scripts/tools/h2_csv_to_npz.py``."""

TRACK_MOTION_FILES = {TRACK_MOTION_NAME: [f"{TRACK_MOTION_DIR}/{TRACK_MOTION_NAME}.csv"]}
"""AMP reference clips (one class)."""

TRACK_CSV_FPS = 30.0
"""Frame rate of the soma-retargeter CSVs (that of the source BVH)."""


def clip_files(name: str) -> tuple[str, dict[str, list[str]]]:
    """Tracking reference (``.npz``) and AMP clips (one class, named after the clip) of the clip ``name``.

    The ``.npz`` is made from ``<name>.csv`` by ``scripts/tools/h2_csv_to_npz.py``.
    """
    return f"{TRACK_MOTION_DIR}/{name}.npz", {name: [f"{TRACK_MOTION_DIR}/{name}.csv"]}


def clip_duration(name: str) -> float:
    """Clip length [s], from the number of CSV frames."""
    with open(f"{TRACK_MOTION_DIR}/{name}.csv") as f:
        frames = sum(1 for _ in f) - 1
    return (frames - 1) / TRACK_CSV_FPS

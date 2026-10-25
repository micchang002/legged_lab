# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL runner configuration for the A1 HIM task: the Go2 HIM runner with WMP's A1 reference motions."""

from __future__ import annotations

from isaaclab.utils import configclass

from legged_lab_tasks.data import DATA_DIR
from legged_lab_tasks.tasks.manager_based.locomotion.go2_him.agents.rsl_rl_him_cfg import Go2HIMRoughRunnerCfg

from ..rough_env_cfg import A1_MOTION_JOINTS

A1_MOTION_DIR = str(DATA_DIR / "motions" / "a1_wmp")
"""WMP's A1 clips (hop1, hop2, trot1, trot2), stored in FL, FR, RL, RR leg order."""


@configclass
class A1HIMRoughRunnerCfg(Go2HIMRoughRunnerCfg):
    """On-policy runner configuration for the A1 HIM rough-terrain task."""

    experiment_name = "a1_him_rough"

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.amp_cfg.motion_dir = A1_MOTION_DIR
        self.algorithm.amp_cfg.joint_names = A1_MOTION_JOINTS


@configclass
class A1HIMRoughRunnerCfg_PLAY(A1HIMRoughRunnerCfg):
    """Play runner configuration (fewer iterations)."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 10

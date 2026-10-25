# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree Go2 velocity-tracking task with the Hybrid Internal Model (HIM) pipeline.

Adapted from the Go1 HIM task (migrated from the NTU thesis legged_gym Go1 environment + custom rsl_rl HIM fork).
The HIM algorithm lives in ``rsl_rl`` and WM_loco's AMP (discriminator, terminal motion capture) in
:mod:`legged_lab_tasks.amp` / :mod:`legged_lab_tasks.rl`; this package holds the Go2 environment and runner
configuration.
"""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Isaac-Velocity-Rough-Unitree-Go2-HIM-v0",
    entry_point="legged_lab_tasks.amp.env:AMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:Go2HIMRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_him_cfg:Go2HIMRoughRunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-Unitree-Go2-HIM-Play-v0",
    entry_point="legged_lab_tasks.amp.env:AMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:Go2HIMRoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_him_cfg:Go2HIMRoughRunnerCfg_PLAY",
    },
)

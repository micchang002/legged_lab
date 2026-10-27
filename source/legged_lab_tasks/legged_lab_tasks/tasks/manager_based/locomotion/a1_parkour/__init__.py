# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree A1 parkour: HIM + depth velocity tracking on the WMP ``a1_amp`` terrains, with WMP's A1 AMP clips.

The task IDs and the experiment name (``a1_him_rough``) are those of the former ``a1_him`` package, so existing runs
and commands keep working.
"""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Isaac-Velocity-Rough-Unitree-A1-HIM-v0",
    entry_point="legged_lab_tasks.amp.env:AMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:A1ParkourEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_him_cfg:A1ParkourRunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-Unitree-A1-HIM-Play-v0",
    entry_point="legged_lab_tasks.amp.env:AMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:A1ParkourEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_him_cfg:A1ParkourRunnerCfg_PLAY",
    },
)

# Extreme Parkour's recurrent depth encoder in the actor (one depth frame, GRU at the camera rate).
gym.register(
    id="Isaac-Velocity-Rough-Unitree-A1-HIM-GRU-v0",
    entry_point="legged_lab_tasks.amp.env:AMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:A1ParkourGRUEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_him_cfg:A1ParkourGRURunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-Unitree-A1-HIM-GRU-Play-v0",
    entry_point="legged_lab_tasks.amp.env:AMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:A1ParkourGRUEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_him_cfg:A1ParkourGRURunnerCfg_PLAY",
    },
)

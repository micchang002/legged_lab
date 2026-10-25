# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree Go1 velocity-tracking task with the Hybrid Internal Model (HIM) pipeline.

Migrated from the NTU thesis legged_gym Go1 environment + custom rsl_rl HIM fork. The HIM algorithm itself lives in the
``rsl_rl`` library (``rsl_rl.models:HIMActor`` / ``rsl_rl.algorithms:HIMPPO``); this package provides the manager-based
environment and the runner configuration.
"""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Isaac-Velocity-Rough-Unitree-Go1-HIM-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:Go1HIMRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_him_cfg:Go1HIMRoughRunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-Unitree-Go1-HIM-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:Go1HIMRoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_him_cfg:Go1HIMRoughRunnerCfg_PLAY",
    },
)

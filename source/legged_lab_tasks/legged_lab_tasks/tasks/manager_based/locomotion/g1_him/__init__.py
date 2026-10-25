# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 velocity-tracking task with the Hybrid Internal Model (HIM) pipeline.

Same environment as the G1 PPO rough task, but with the HIM observation layout and the
``rsl_rl.models:HIMActor`` / ``rsl_rl.algorithms:HIMPPO`` agent instead of plain PPO.
"""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Isaac-Velocity-Rough-G1-HIM-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:G1HIMRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_him_cfg:G1HIMRoughRunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-G1-HIM-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:G1HIMRoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_him_cfg:G1HIMRoughRunnerCfg_PLAY",
    },
)

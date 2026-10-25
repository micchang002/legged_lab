# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree A1 version of the Go2 HIM + WMP AMP task.

The environment, rewards, terrains and runner are those of :mod:`..go2_him`; only the robot model and the AMP
reference clips (WMP's original A1 mocap motions) change.
"""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Isaac-Velocity-Rough-Unitree-A1-HIM-v0",
    entry_point="legged_lab_tasks.tasks.manager_based.locomotion.go2_him.amp_env:Go2HIMAMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:A1HIMRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_him_cfg:A1HIMRoughRunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-Unitree-A1-HIM-Play-v0",
    entry_point="legged_lab_tasks.tasks.manager_based.locomotion.go2_him.amp_env:Go2HIMAMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:A1HIMRoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_him_cfg:A1HIMRoughRunnerCfg_PLAY",
    },
)

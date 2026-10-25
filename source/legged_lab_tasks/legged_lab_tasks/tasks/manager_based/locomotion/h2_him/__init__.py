# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree H2 velocity-tracking task with the Hybrid Internal Model (HIM) pipeline.

Same HIM pipeline as the Go1 HIM task (``rsl_rl.models:HIMActor`` / ``rsl_rl.algorithms:HIMPPO``) applied to the H2
humanoid, but with the Unitree H1 humanoid reward set instead of the Go1 quadruped rewards. Training adds the Go2 HIM
AMP style reward, using H2 reference clips retargeted with soma-retargeter (see ``AMP_MOTION_FILES`` in
``rough_env_cfg.py``), with the discriminator conditioned on the motion class of each robot's terrain.
"""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Isaac-Velocity-Rough-Unitree-H2-HIM-v0",
    entry_point="legged_lab_tasks.amp.env:ConditionalAMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:H2HIMRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_him_cfg:H2HIMRoughRunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-Unitree-H2-HIM-Play-v0",
    entry_point="legged_lab_tasks.amp.env:ConditionalAMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:H2HIMRoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_him_cfg:H2HIMRoughRunnerCfg_PLAY",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-H1Terrain-Unitree-H2-HIM-v0",
    entry_point="legged_lab_tasks.amp.env:ConditionalAMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:H2HIMRoughH1TerrainEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_him_cfg:H2HIMRoughH1TerrainRunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-H1Terrain-Unitree-H2-HIM-Play-v0",
    entry_point="legged_lab_tasks.amp.env:ConditionalAMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:H2HIMRoughH1TerrainEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_him_cfg:H2HIMRoughH1TerrainRunnerCfg_PLAY",
    },
)

gym.register(
    id="Isaac-Velocity-Flat-Unitree-H2-HIM-v0",
    entry_point="legged_lab_tasks.amp.env:ConditionalAMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:H2HIMFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_him_cfg:H2HIMFlatRunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Flat-Unitree-H2-HIM-Play-v0",
    entry_point="legged_lab_tasks.amp.env:ConditionalAMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:H2HIMFlatEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_him_cfg:H2HIMFlatRunnerCfg_PLAY",
    },
)

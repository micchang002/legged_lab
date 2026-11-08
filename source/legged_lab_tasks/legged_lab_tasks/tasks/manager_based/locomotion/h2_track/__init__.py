# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree H2 whole-body motion tracking (the ``flash_step`` soma-retargeter clip) on flat ground.

Proprioceptive H2 HIM actor with a reference-motion command, BeyondMimic-style tracking rewards and the H2 HIM AMP
style reward. Build the reference first with ``scripts/tools/h2_csv_to_npz.py`` (see ``track_env_cfg.py``).
"""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-Tracking-Flat-Unitree-H2-FlashStep-v0",
    entry_point="legged_lab_tasks.amp.env:ConditionalAMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.track_env_cfg:H2TrackFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_track_cfg:H2TrackFlatRunnerCfg",
    },
)

gym.register(
    id="Isaac-Tracking-Flat-Unitree-H2-FlashStep-Play-v0",
    entry_point="legged_lab_tasks.amp.env:ConditionalAMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.track_env_cfg:H2TrackFlatEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_track_cfg:H2TrackFlatRunnerCfg_PLAY",
    },
)

gym.register(
    id="Isaac-Tracking-Flat-Unitree-H2-FlashStepDance-v0",
    entry_point="legged_lab_tasks.amp.env:ConditionalAMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.track_env_cfg:H2TrackFlashStepDanceEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_track_cfg:H2TrackFlashStepDanceRunnerCfg",
    },
)

gym.register(
    id="Isaac-Tracking-Flat-Unitree-H2-FlashStepDance-Play-v0",
    entry_point="legged_lab_tasks.amp.env:ConditionalAMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.track_env_cfg:H2TrackFlashStepDanceEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_track_cfg:H2TrackFlashStepDanceRunnerCfg_PLAY",
    },
)

gym.register(
    id="Isaac-Tracking-Flat-Unitree-H2-Screencast1038-v0",
    entry_point="legged_lab_tasks.amp.env:ConditionalAMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.track_env_cfg:H2TrackScreencast1038EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_track_cfg:H2TrackScreencast1038RunnerCfg",
    },
)

gym.register(
    id="Isaac-Tracking-Flat-Unitree-H2-Screencast1038-Play-v0",
    entry_point="legged_lab_tasks.amp.env:ConditionalAMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.track_env_cfg:H2TrackScreencast1038EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_track_cfg:H2TrackScreencast1038RunnerCfg_PLAY",
    },
)

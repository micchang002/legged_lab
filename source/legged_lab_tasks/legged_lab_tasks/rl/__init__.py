# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL extensions shared by the tasks: the HIM actor with a recurrent depth encoder, HIM actor configurations and
the AMP + HIM-PPO algorithms."""

from .amp_him_ppo import AMPHIMPPO, ConditionalAMPHIMPPO  # noqa: F401
from .him_gru_actor import HIMDepthGRUActor  # noqa: F401
from .rsl_rl_cfg import (  # noqa: F401
    AMPCfg,
    AMPHIMPPOCfg,
    ConditionalAMPCfg,
    ConditionalAMPHIMPPOCfg,
    HIMActorModelCfg,
    HIMDepthActorModelCfg,
    HIMDepthGRUActorModelCfg,
    WMPAMPCfg,
)

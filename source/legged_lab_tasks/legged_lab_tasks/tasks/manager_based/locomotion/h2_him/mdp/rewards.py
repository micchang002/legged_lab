# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom reward functions for the Unitree H2 HIM environment."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def feet_too_near_humanoid(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), threshold: float = 0.2
) -> torch.Tensor:
    """Penalize the two feet for being closer together than ``threshold`` (keeps the stance from collapsing inward).

    ``asset_cfg.body_names`` must resolve to exactly the two foot bodies. The penalty is ``clamp(threshold - d, min=0)``
    where ``d`` is the 3D distance between the two foot bodies, so it is zero once the feet are at least ``threshold``
    apart and grows linearly as they get closer (apply a negative weight).
    """
    assert len(asset_cfg.body_ids) == 2
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    distance = torch.norm(feet_pos[:, 0] - feet_pos[:, 1], dim=-1)
    return (threshold - distance).clamp(min=0)


def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, ratio: float = 4.0) -> torch.Tensor:
    """wmp_go1 ``feet_stumble``: 1 if any foot's horizontal contact force exceeds ``ratio`` times its vertical force.

    A foot hitting a stair riser, gap edge or block side is pushed mostly sideways, unlike a foot standing on a surface.
    Applies on every terrain (apply a negative weight).
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids]
    return torch.any(torch.norm(forces[..., :2], dim=-1) > ratio * torch.abs(forces[..., 2]), dim=1).float()

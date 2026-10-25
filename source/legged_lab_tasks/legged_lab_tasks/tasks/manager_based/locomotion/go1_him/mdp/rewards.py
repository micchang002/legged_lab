# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom reward functions for the Go1 HIM environment.

These port the NTU thesis legged_gym Go1 rewards that have no off-the-shelf Isaac Lab equivalent. Currently this
provides the gait-symmetry ("gait") reward.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.managers.manager_term_cfg import RewardTermCfg
from isaaclab.sensors import RayCaster

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def joint_deviation_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize joint positions that deviate from the default one using an L2 (squared) kernel.

    L2 variant of :func:`isaaclab.envs.mdp.joint_deviation_l1`. Used as the Go1 HIM "stand-nice" posture penalty
    (penalizing deviation from the default standing joint configuration).
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # compute deviation from the default joint positions
    angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(angle), dim=1)


def base_height_l2_clipped(
    env: ManagerBasedRLEnv,
    target_height: float,
    sensor_cfg: SceneEntityCfg | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    clip_height: float = 1.0,
) -> torch.Tensor:
    """Penalize base height from a target (terrain-relative), robust to missed scanner rays.

    This is a thesis-faithful replacement for :func:`isaaclab.envs.mdp.base_height_l2`. Two differences make it safe
    and match legged_gym's ``_reward_base_height``:

    1. **Inf-safe terrain height**: Isaac Lab's ray-caster fills *missed* rays with ``inf``. Averaging those (as the
       stock reward does) yields ``inf`` -> ``inf`` reward -> ``NaN`` advantages -> ``NaN`` policy std. Here the
       terrain height is the mean over **finite (hit) rays only**.
    2. **Clipped height**: the base height (relative to terrain) is clipped to ``[-clip_height, clip_height]`` before
       the squared error, exactly as legged_gym clips ``base_height`` to ``[-1, 1]``. This bounds the penalty when the
       robot falls or jumps.

    Args:
        target_height: Desired base height above the terrain.
        sensor_cfg: Height-scanner sensor. If ``None``, world-frame height is used (flat-terrain assumption).
        asset_cfg: The robot asset.
        clip_height: Clipping bound for the (terrain-relative) base height. Defaults to 1.0.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    base_z = asset.data.root_pos_w[:, 2]
    if sensor_cfg is not None:
        sensor: RayCaster = env.scene[sensor_cfg.name]
        hits_z = sensor.data.ray_hits_w[..., 2]
        finite = torch.isfinite(hits_z)
        # Mean terrain height over hit rays only; if all rays miss, fall back to 0.0 terrain height.
        terrain_z = torch.where(finite, hits_z, torch.zeros_like(hits_z)).sum(dim=1) / finite.sum(dim=1).clamp(min=1)
        height = base_z - terrain_z
    else:
        height = base_z
    height = torch.clamp(height, -clip_height, clip_height)
    return torch.square(height - target_height)


class GaitReward(ManagerTermBase):
    """Penalize deviation from a target inter-leg gait symmetry (thesis ``gait`` reward).

    The reward is the (absolute) sum of squared differences between the thigh+calf joint positions of the leg pairs
    that should move in sync for the chosen gait:

    - ``trot``:  FL~RR and FR~RL (diagonal pairs)
    - ``pace``:  FL~RL and FR~RR (lateral pairs)
    - ``bound``: FL~FR and RL~RR (front/back pairs)
    - ``pronk``: all four legs in sync

    This is a direct port of ``legged_gym``'s ``_reward_gait`` but resolves the per-leg thigh/calf joint indices **by
    name** (``FL_thigh_joint``, ``FL_calf_joint``, ...) so it is robust to Isaac Lab's joint ordering, which differs
    from legged_gym's URDF order.

    The returned value is a penalty magnitude (>= 0); apply a negative weight (thesis uses ``-0.01``).
    """

    _LEGS = ("FL", "FR", "RL", "RR")
    _PARTS = ("thigh", "calf")

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        self._asset = env.scene[asset_cfg.name]
        joint_names = self._asset.joint_names

        # Resolve, per leg, the [thigh, calf] joint indices by name.
        self._leg_ids: dict[str, torch.Tensor] = {}
        for leg in self._LEGS:
            ids = []
            for part in self._PARTS:
                key = f"{leg}_{part}"
                matches = [i for i, name in enumerate(joint_names) if key in name]
                if not matches:
                    raise ValueError(
                        f"GaitReward: could not find a joint matching '{key}' among joints {joint_names}."
                    )
                ids.append(matches[0])
            self._leg_ids[leg] = torch.tensor(ids, device=env.device, dtype=torch.long)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        gait_type: str = "trot",
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        q = self._asset.data.joint_pos
        fl = q[:, self._leg_ids["FL"]]
        fr = q[:, self._leg_ids["FR"]]
        rl = q[:, self._leg_ids["RL"]]
        rr = q[:, self._leg_ids["RR"]]

        if gait_type == "trot":
            error = torch.sum(torch.square(fl - rr), dim=1) + torch.sum(torch.square(fr - rl), dim=1)
        elif gait_type == "pace":
            error = torch.sum(torch.square(fl - rl), dim=1) + torch.sum(torch.square(fr - rr), dim=1)
        elif gait_type == "bound":
            error = torch.sum(torch.square(fl - fr), dim=1) + torch.sum(torch.square(rl - rr), dim=1)
        elif gait_type == "pronk":
            error = (
                torch.sum(torch.square(fl - rr), dim=1)
                + torch.sum(torch.square(fl - fr), dim=1)
                + torch.sum(torch.square(fl - rl), dim=1)
            )
        else:
            raise ValueError(f"GaitReward: unknown gait_type '{gait_type}'. Expected trot/pace/bound/pronk.")

        return torch.abs(error)

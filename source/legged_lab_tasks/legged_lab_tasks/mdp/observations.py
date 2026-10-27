# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation terms shared by the locomotion tasks.

:func:`one_step_obs` is the HIM one-step observation of the quadruped (12-joint) tasks. HIM consumes a *stacked history*
of a single fixed-layout "one-step" observation. To obtain per-timestep history blocks (``[o_{t-H+1}, ..., o_t]``)
rather than per-term history, the whole one-step observation is produced by a single observation term that is then
given a group-level ``history_length``. The most recent one-step observation is therefore the last ``45`` entries of
the flattened history. The 45-d layout is::

    [ base_ang_vel(3), projected_gravity(3), velocity_commands(3),
      joint_pos_rel(12), joint_vel_rel(12), last_action(12) ]

The (privileged) base *linear* velocity is intentionally excluded: the HIM estimator reconstructs it from the
observation history. The critic observation prepends the true base linear velocity so the estimator can be supervised.

:class:`DepthImage` provides the RENet-style depth observation: the last frames of a ray-cast RealSense depth camera,
post-processed (range clip, noise, edge crop, resize) the same way the real images must be at deployment.
:class:`DepthFrameUpdated` flags the steps at which it takes in a new camera frame.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.managers.manager_term_cfg import ObservationTermCfg
from isaaclab.sensors import RayCasterCamera

from isaaclab_tasks.manager_based.locomotion.velocity import mdp

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# Per-component additive-uniform noise scales for the 45-d one-step observation.
_NOISE_SCALES = [0.2] * 3 + [0.05] * 3 + [0.0] * 3 + [0.01] * 12 + [1.5] * 12 + [0.0] * 12
_NOISE_VEC_CACHE: dict[torch.device, torch.Tensor] = {}


def _noise_vec(device: torch.device) -> torch.Tensor:
    """Return (and cache) the per-component noise-scale vector for a device."""
    vec = _NOISE_VEC_CACHE.get(device)
    if vec is None:
        vec = torch.tensor(_NOISE_SCALES, device=device)
        _NOISE_VEC_CACHE[device] = vec
    return vec


def one_step_obs(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    add_noise: bool = False,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Compute the 45-d one-step locomotion observation.

    Args:
        env: The environment instance.
        command_name: Name of the velocity command term.
        add_noise: If True, add per-component additive-uniform noise (used for the policy view; disabled for the
            clean critic view and for play).
        asset_cfg: The robot asset configuration.

    Returns:
        Tensor of shape ``(num_envs, 45)``.
    """
    ang_vel = mdp.base_ang_vel(env, asset_cfg=asset_cfg)
    gravity = mdp.projected_gravity(env, asset_cfg=asset_cfg)
    commands = mdp.generated_commands(env, command_name=command_name)
    joint_pos = mdp.joint_pos_rel(env, asset_cfg=asset_cfg)
    joint_vel = mdp.joint_vel_rel(env, asset_cfg=asset_cfg)
    last_action = mdp.last_action(env)

    obs = torch.cat([ang_vel, gravity, commands, joint_pos, joint_vel, last_action], dim=-1)

    if add_noise:
        noise = (2.0 * torch.rand_like(obs) - 1.0) * _noise_vec(obs.device)
        obs = obs + noise

    return obs


class DepthImage(ManagerTermBase):
    """Stack of the most recent depth frames from a ray-caster depth camera (RENet VP-estimator input).

    Each new camera frame is processed as in RENet (Sec. III-C "Raycaster Randomization"):

    1. Depth is capped at ``max_depth`` (missed rays read as ``max_depth``).
    2. (optional) Multiplicative distance noise ``d * (1 + U(-distance_noise, distance_noise))`` plus additive Gaussian
       noise with standard deviation ``gaussian_noise_std`` (in meters), then re-clipped to ``[0, max_depth]``.
    3. The noisy image borders are cropped by ``crop = (top, bottom, left, right)`` pixels and the central region is
       resized (bilinear) to ``output_size = (height, width)``.
    4. Depth is normalized to ``[-0.5, 0.5]`` via ``d / max_depth - 0.5``.

    The camera usually updates slower than the policy (e.g. 10 Hz vs 50 Hz). The term therefore keeps its own buffer of
    the last ``num_frames`` *distinct* camera frames (detected through :attr:`RayCasterCamera.frame`) instead of using
    the observation-manager history, which would stack repeated copies of the same frame. The output has shape
    ``(num_envs, num_frames, height, width)``, oldest frame first. Apply the same crop/resize/normalization to the real
    RealSense images at deployment.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._sensor_name = cfg.params["sensor_cfg"].name
        self._num_frames = cfg.params.get("num_frames", 2)
        height, width = cfg.params.get("output_size", (48, 64))
        self._frames = torch.zeros(self.num_envs, self._num_frames, height, width, device=self.device)
        # Camera frame counter of the last frame pushed into the buffer (-1: buffer must be refilled).
        self._last_frame = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._last_frame[env_ids] = -1

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        max_depth: float = 2.0,
        crop: tuple[int, int, int, int] = (0, 0, 0, 0),
        output_size: tuple[int, int] = (48, 64),
        num_frames: int = 2,
        add_noise: bool = True,
        distance_noise: float = 0.01,
        gaussian_noise_std: float = 0.1,
    ) -> torch.Tensor:
        sensor: RayCasterCamera = env.scene.sensors[sensor_cfg.name]
        # Accessing the data first triggers the (lazy) sensor update, so that the frame counter is current.
        depth = sensor.data.output["distance_to_image_plane"][..., 0]
        frame = sensor.frame

        refill = self._last_frame < 0
        new_frame = refill | (frame != self._last_frame)
        if not torch.any(new_frame):
            return self._frames

        ids = new_frame.nonzero(as_tuple=False).squeeze(-1)
        image = self._process(depth[ids], max_depth, crop, output_size, add_noise, distance_noise, gaussian_noise_std)
        # Shift the history of envs with a new frame and append it (most recent last).
        self._frames[ids] = torch.cat((self._frames[ids, 1:], image.unsqueeze(1)), dim=1)
        # Freshly reset envs: fill the whole history with the current frame.
        refill_ids = refill.nonzero(as_tuple=False).squeeze(-1)
        if len(refill_ids) > 0:
            self._frames[refill_ids] = self._frames[refill_ids, -1:].expand(-1, self._num_frames, -1, -1)
        self._last_frame[ids] = frame[ids]
        return self._frames

    @staticmethod
    def _process(
        depth: torch.Tensor,
        max_depth: float,
        crop: tuple[int, int, int, int],
        output_size: tuple[int, int],
        add_noise: bool,
        distance_noise: float,
        gaussian_noise_std: float,
    ) -> torch.Tensor:
        """Clip, corrupt, crop, resize and normalize a batch of raw depth images of shape ``(N, H, W)``."""
        depth = torch.nan_to_num(depth, nan=max_depth, posinf=max_depth, neginf=0.0).clamp(0.0, max_depth)
        if add_noise:
            depth = depth * (1.0 + distance_noise * (2.0 * torch.rand_like(depth) - 1.0))
            depth = depth + gaussian_noise_std * torch.randn_like(depth)
            depth = depth.clamp(0.0, max_depth)
        top, bottom, left, right = crop
        depth = depth[:, top : depth.shape[1] - bottom, left : depth.shape[2] - right]
        depth = F.interpolate(depth.unsqueeze(1), size=output_size, mode="bilinear", align_corners=False).squeeze(1)
        return depth / max_depth - 0.5


class DepthFrameUpdated(ManagerTermBase):
    """1 at the steps where :class:`DepthImage` takes in a new camera frame, else 0; shape ``(num_envs, 1)``.

    Like :class:`DepthImage`, a step has a new frame when the camera's frame counter changed, and the first step after
    a reset always has one. A recurrent depth encoder steps on these steps only (Extreme Parkour). At deployment, set
    it to 1 when a new RealSense image arrives.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        # Camera frame counter at the last step (-1: reset).
        self._last_frame = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._last_frame[env_ids] = -1

    def __call__(self, env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
        sensor: RayCasterCamera = env.scene.sensors[sensor_cfg.name]
        # Accessing the data first triggers the (lazy) sensor update, so that the frame counter is current.
        sensor.data.output
        frame = sensor.frame
        updated = (self._last_frame < 0) | (frame != self._last_frame)
        self._last_frame[:] = frame
        return updated.float().unsqueeze(-1)

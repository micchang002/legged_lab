# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""HIM actor with a depth-image encoder (vision + proprioception).

:class:`HIMDepthActor` extends :class:`~rsl_rl.models.HIMActor` with a lightweight CNN encoder for one or more 2D
(``B, C, H, W``) actor observation groups, e.g. a stack of the last two depth frames from a RealSense-like camera (as
in RENet, Zhang et al. 2025). The policy MLP consumes::

    [current one-step obs, HIM velocity estimate, HIM latent, extra 1D groups, depth embedding(s)]

Unlike the HIM estimator (trained by its own self-supervised objective and detached from the policy), the depth
encoder is trained end-to-end by the PPO loss.

Observation group conventions are the same as :class:`HIMActor`: the *first 1D* actor group is the flattened
proprioceptive history consumed by the estimator; remaining 1D groups are concatenated straight into the policy MLP;
all 4D groups are routed through their own CNN encoders.
"""

from __future__ import annotations

import copy
import torch
import torch.nn as nn
from tensordict import TensorDict
from typing import Any

from rsl_rl.models.him_actor import HIMActor
from rsl_rl.modules import CNN, HiddenState
from rsl_rl.utils import resolve_nn_activation


class HIMDepthActor(HIMActor):
    """HIM actor with CNN depth encoder(s) feeding the policy MLP."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        cnn_cfg: dict[str, Any] | None = None,
        depth_latent_dim: int = 32,
        **kwargs,
    ) -> None:
        """Initialize the HIM depth actor.

        Args:
            obs: Observation dictionary from the environment.
            obs_groups: Mapping from observation sets to observation groups.
            obs_set: Observation set for this model (``"actor"``).
            output_dim: Action dimension.
            cnn_cfg: Configuration of the CNN encoder (see :class:`~rsl_rl.modules.CNN`). The same configuration is
                used for every 2D observation group. The CNN output must be flattened.
            depth_latent_dim: Output dimension of the linear projection applied after each CNN.
            **kwargs: Forwarded to :class:`HIMActor`.
        """
        if cnn_cfg is None:
            raise ValueError("HIMDepthActor requires a `cnn_cfg`.")
        # Must be set before ``super().__init__`` because it calls ``_get_latent_dim`` to size the MLP.
        self.depth_latent_dim = depth_latent_dim
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)

        # Build one CNN (+ linear projection) per 2D observation group.
        activation_mod = resolve_nn_activation(kwargs.get("activation", "elu"))
        self.depth_encoders = nn.ModuleDict()
        for group, hw, channels in zip(self.obs_groups_2d, self.obs_dims_2d, self.obs_channels_2d):
            cnn = CNN(input_dim=hw, input_channels=channels, **cnn_cfg)
            if cnn.output_channels is not None:
                raise ValueError("The output of the CNN must be flattened (`flatten=True`).")
            self.depth_encoders[group] = nn.Sequential(
                cnn, nn.Linear(int(cnn.output_dim), depth_latent_dim), activation_mod  # type: ignore
            )

    def _get_obs_dim(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str) -> tuple[list[str], int]:
        """Split the actor groups into 1D (HIM history + extras) and 2D (depth) groups."""
        groups_1d: list[str] = []
        self.obs_groups_2d: list[str] = []
        self.obs_dims_2d: list[tuple[int, int]] = []
        self.obs_channels_2d: list[int] = []
        obs_dim_1d = 0
        for group in obs_groups[obs_set]:
            shape = obs[group].shape
            if len(shape) == 4:  # B, C, H, W
                self.obs_groups_2d.append(group)
                self.obs_dims_2d.append((int(shape[2]), int(shape[3])))
                self.obs_channels_2d.append(int(shape[1]))
            elif len(shape) == 2:  # B, D
                groups_1d.append(group)
                obs_dim_1d += shape[-1]
            else:
                raise ValueError(f"Invalid observation shape for '{group}': {tuple(shape)}")
        if not groups_1d:
            raise ValueError("HIMDepthActor requires a 1D proprioceptive history as the first 1D actor group.")
        if not self.obs_groups_2d:
            raise ValueError("HIMDepthActor requires at least one 2D actor observation group. Use HIMActor instead.")
        self.history_dim = obs[groups_1d[0]].shape[-1]
        self.num_extra = obs_dim_1d - self.history_dim
        return groups_1d, obs_dim_1d

    def _get_latent_dim(self) -> int:
        """Policy MLP input: the HIM actor latent plus one depth embedding per 2D group."""
        return super()._get_latent_dim() + self.depth_latent_dim * len(self.obs_groups_2d)

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Build the policy MLP input: HIM latent (1D groups) + depth embeddings (2D groups)."""
        parts = [super().get_latent(obs, masks, hidden_state)]
        parts += [self.depth_encoders[group](obs[group]) for group in self.obs_groups_2d]
        return torch.cat(parts, dim=-1)

    def as_jit(self) -> nn.Module:
        """Return a TorchScript-friendly inference module (estimator + depth encoders + policy MLP)."""
        return _TorchHIMDepthActor(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        """Return an ONNX-export inference module (estimator + depth encoders + policy MLP)."""
        return _OnnxHIMDepthActor(self, verbose)


class _TorchHIMDepthActor(nn.Module):
    """Exportable HIM depth actor for TorchScript.

    Inputs are the concatenated 1D actor observations ``[history | extra]`` and a list of 2D observations ordered as
    the actor's 2D observation groups.
    """

    def __init__(self, model: HIMDepthActor) -> None:
        super().__init__()
        self.num_one_step_obs = model.num_one_step_obs
        self.num_vel = model.num_vel
        self.history_dim = model.history_dim
        self.num_extra = model.num_extra
        self.encoder = copy.deepcopy(model.estimator.encoder)
        self.depth_encoders = nn.ModuleList([copy.deepcopy(model.depth_encoders[g]) for g in model.obs_groups_2d])
        self.mlp = copy.deepcopy(model.mlp)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()

    def forward(self, x: torch.Tensor, depth: list[torch.Tensor]) -> torch.Tensor:
        history = x[:, : self.history_dim]
        enc = self.encoder(history)
        vel = enc[:, : self.num_vel]
        latent = enc[:, self.num_vel :]
        current_obs = history[:, -self.num_one_step_obs :]
        parts = [current_obs, vel, latent]
        if self.num_extra > 0:
            parts.append(x[:, self.history_dim :])
        for i, depth_encoder in enumerate(self.depth_encoders):
            parts.append(depth_encoder(depth[i]))
        return self.deterministic_output(self.mlp(torch.cat(parts, dim=-1)))

    @torch.jit.export
    def reset(self) -> None:
        pass


class _OnnxHIMDepthActor(nn.Module):
    """Exportable HIM depth actor for ONNX (inputs: ``obs`` then one tensor per 2D group)."""

    is_recurrent: bool = False

    def __init__(self, model: HIMDepthActor, verbose: bool) -> None:
        super().__init__()
        self.verbose = verbose
        self.num_one_step_obs = model.num_one_step_obs
        self.num_vel = model.num_vel
        self.history_dim = model.history_dim
        self.num_extra = model.num_extra
        self.encoder = copy.deepcopy(model.estimator.encoder)
        self.depth_encoders = nn.ModuleList([copy.deepcopy(model.depth_encoders[g]) for g in model.obs_groups_2d])
        self.mlp = copy.deepcopy(model.mlp)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()
        self.input_size = model.obs_dim
        self.obs_groups_2d = model.obs_groups_2d
        self.obs_dims_2d = model.obs_dims_2d
        self.obs_channels_2d = model.obs_channels_2d

    def forward(self, x: torch.Tensor, *depth: torch.Tensor) -> torch.Tensor:
        history = x[:, : self.history_dim]
        enc = self.encoder(history)
        vel = enc[:, : self.num_vel]
        latent = enc[:, self.num_vel :]
        current_obs = history[:, -self.num_one_step_obs :]
        parts = [current_obs, vel, latent]
        if self.num_extra > 0:
            parts.append(x[:, self.history_dim :])
        for i, depth_encoder in enumerate(self.depth_encoders):
            parts.append(depth_encoder(depth[i]))
        return self.deterministic_output(self.mlp(torch.cat(parts, dim=-1)))

    def get_dummy_inputs(self) -> tuple[torch.Tensor, ...]:
        dummy_2d = [
            torch.zeros(1, c, h, w) for c, (h, w) in zip(self.obs_channels_2d, self.obs_dims_2d)
        ]
        return (torch.zeros(1, self.input_size), *dummy_2d)

    @property
    def input_names(self) -> list[str]:
        return ["obs", *self.obs_groups_2d]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]

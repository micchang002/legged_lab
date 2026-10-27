# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""HIM depth actor with a GRU memory.

:class:`HIMDepthGRUActor` extends ``rsl_rl.models:HIMDepthActor`` with a GRU over the depth actor's policy input::

    features = [current one-step obs, HIM velocity estimate, HIM latent, extra 1D groups, depth embedding(s)]
    policy MLP input = [features, GRU(features)]

The features also skip the GRU, so the policy still sees the current step as the feedforward actor does, and the GRU
adds memory beyond the HIM history and the stacked depth frames (e.g. of an obstacle that has left the camera view).
The GRU is trained by the PPO loss with truncated backpropagation through each rollout (HIM-PPO's recurrent
mini-batches); the HIM estimator is trained as before.
"""

from __future__ import annotations

import copy
import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.models import HIMDepthActor
from rsl_rl.modules import RNN, HiddenState
from rsl_rl.utils import unpad_trajectories


class HIMDepthGRUActor(HIMDepthActor):
    """:class:`~rsl_rl.models.HIMDepthActor` with a GRU memory feeding the policy MLP."""

    is_recurrent: bool = True

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        rnn_hidden_dim: int = 256,
        rnn_num_layers: int = 1,
        **kwargs,
    ) -> None:
        """Initialize the HIM depth GRU actor.

        Args:
            obs: Observation dictionary from the environment.
            obs_groups: Mapping from observation sets to observation groups.
            obs_set: Observation set for this model (``"actor"``).
            output_dim: Action dimension.
            rnn_hidden_dim: Dimension of the GRU hidden state.
            rnn_num_layers: Number of GRU layers.
            **kwargs: Forwarded to :class:`~rsl_rl.models.HIMDepthActor`.
        """
        # Must be set before ``super().__init__`` because it calls ``_get_latent_dim`` to size the MLP.
        self.rnn_hidden_dim = rnn_hidden_dim
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        self.feature_dim = super()._get_latent_dim()
        self.rnn = RNN(self.feature_dim, rnn_hidden_dim, rnn_num_layers, "gru")

    def _get_latent_dim(self) -> int:
        """Policy MLP input: the depth actor's features plus the GRU output."""
        return super()._get_latent_dim() + self.rnn_hidden_dim

    def get_features(self, obs: TensorDict) -> torch.Tensor:
        """The depth actor's policy input, for observations with any leading batch dimensions (e.g. time, env)."""
        history = obs[self.obs_groups[0]]
        vel, latent = self.estimator(history)
        parts = [history[..., -self.num_one_step_obs :], vel, latent]
        parts += [obs[group] for group in self.obs_groups[1:]]
        for group in self.obs_groups_2d:
            image = obs[group]
            embedding = self.depth_encoders[group](image.flatten(0, -4))
            parts.append(embedding.unflatten(0, image.shape[:-3]))
        return torch.cat(parts, dim=-1)

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Build the policy MLP input ``[features, GRU(features)]``.

        During the rollout, ``obs`` is one step of all envs. During the update, it holds zero-padded trajectories
        ``(time, trajectory, ...)`` and the result is unpadded to ``(time, env, ...)``.
        """
        features = self.get_features(obs)
        memory = self.rnn(features, masks, hidden_state)
        if masks is None:
            memory = memory.squeeze(0)
        else:
            features = unpad_trajectories(features, masks)
        return torch.cat([features, memory], dim=-1)

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        """Reset the GRU hidden state of all envs, or of the done envs."""
        self.rnn.reset(dones, hidden_state)

    def get_hidden_state(self) -> HiddenState:
        """Return the GRU hidden state."""
        return self.rnn.hidden_state  # type: ignore

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        """Detach the GRU hidden state for truncated backpropagation."""
        self.rnn.detach_hidden_state(dones)

    def as_jit(self) -> nn.Module:
        """Return a TorchScript-friendly inference module that keeps the GRU hidden state of one robot."""
        return _TorchHIMDepthGRUActor(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        """Return an ONNX-export inference module with the GRU hidden state as an input and an output."""
        return _OnnxHIMDepthGRUActor(self, verbose)


class _HIMDepthGRUExport(nn.Module):
    """Inference copy of a :class:`HIMDepthGRUActor` (estimator encoder, depth encoders, GRU and policy MLP).

    The 1D input is the concatenated 1D actor observations ``[history | extra]``.
    """

    def __init__(self, model: HIMDepthGRUActor) -> None:
        super().__init__()
        self.num_one_step_obs = model.num_one_step_obs
        self.num_vel = model.num_vel
        self.history_dim = model.history_dim
        self.num_extra = model.num_extra
        self.encoder = copy.deepcopy(model.estimator.encoder)
        self.depth_encoders = nn.ModuleList([copy.deepcopy(model.depth_encoders[g]) for g in model.obs_groups_2d])
        self.rnn = copy.deepcopy(model.rnn.rnn)
        self.mlp = copy.deepcopy(model.mlp)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()

    def features(self, x: torch.Tensor, depth: list[torch.Tensor]) -> torch.Tensor:
        history = x[:, : self.history_dim]
        enc = self.encoder(history)
        parts = [history[:, -self.num_one_step_obs :], enc[:, : self.num_vel], enc[:, self.num_vel :]]
        if self.num_extra > 0:
            parts.append(x[:, self.history_dim :])
        for i, depth_encoder in enumerate(self.depth_encoders):
            parts.append(depth_encoder(depth[i]))
        return torch.cat(parts, dim=-1)

    def act(self, features: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        return self.deterministic_output(self.mlp(torch.cat([features, memory], dim=-1)))


class _TorchHIMDepthGRUActor(_HIMDepthGRUExport):
    """Exportable HIM depth GRU actor for TorchScript.

    Inputs are the 1D observations and a list of 2D observations ordered as the actor's 2D observation groups. The
    GRU hidden state is kept inside the module for a batch of one; call ``reset()`` when the robot is reset.
    """

    def __init__(self, model: HIMDepthGRUActor) -> None:
        super().__init__(model)
        self.register_buffer("hidden_state", torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size))

    def forward(self, x: torch.Tensor, depth: list[torch.Tensor]) -> torch.Tensor:
        features = self.features(x, depth)
        memory, h = self.rnn(features.unsqueeze(0), self.hidden_state)
        self.hidden_state[:] = h  # type: ignore
        return self.act(features, memory.squeeze(0))

    @torch.jit.export
    def reset(self) -> None:
        self.hidden_state[:] = 0.0  # type: ignore


class _OnnxHIMDepthGRUActor(_HIMDepthGRUExport):
    """Exportable HIM depth GRU actor for ONNX.

    Inputs are ``obs``, one tensor per 2D group, then ``h_in``; outputs are ``actions`` and ``h_out``. Feed ``h_out``
    back as the next ``h_in``, and zeros after a reset.
    """

    is_recurrent: bool = True

    def __init__(self, model: HIMDepthGRUActor, verbose: bool) -> None:
        super().__init__(model)
        self.verbose = verbose
        self.input_size = model.obs_dim
        self.obs_groups_2d = model.obs_groups_2d
        self.obs_dims_2d = model.obs_dims_2d
        self.obs_channels_2d = model.obs_channels_2d

    def forward(self, x: torch.Tensor, *inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        *depth, h_in = inputs
        features = self.features(x, depth)
        memory, h_out = self.rnn(features.unsqueeze(0), h_in)
        return self.act(features, memory.squeeze(0)), h_out

    def get_dummy_inputs(self) -> tuple[torch.Tensor, ...]:
        dummy_2d = [torch.zeros(1, c, h, w) for c, (h, w) in zip(self.obs_channels_2d, self.obs_dims_2d)]
        h_in = torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size)
        return (torch.zeros(1, self.input_size), *dummy_2d, h_in)

    @property
    def input_names(self) -> list[str]:
        return ["obs", *self.obs_groups_2d, "h_in"]

    @property
    def output_names(self) -> list[str]:
        return ["actions", "h_out"]

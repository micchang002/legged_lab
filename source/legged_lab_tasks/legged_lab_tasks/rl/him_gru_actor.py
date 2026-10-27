# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""HIM actor with a recurrent depth encoder, as in Extreme Parkour (Cheng et al. 2024).

:class:`HIMDepthGRUActor` replaces the depth embedding of ``rsl_rl.models:HIMDepthActor`` with Extreme Parkour's
``RecurrentDepthBackbone``::

    depth frame -> CNN -> 32 ┐
    current one-step obs ────┴-> MLP (128) -> 32 -> GRU (512) -> Linear + tanh -> depth latent (32)

    policy MLP input = [current one-step obs, HIM velocity estimate, HIM latent, extra 1D groups, depth latent]

As in Extreme Parkour, the GRU steps only when a new camera frame arrives (the ``depth_updated`` observation, at the
camera rate); in between, its hidden state and the depth latent are held. The depth observation is a single frame:
the memory is in the GRU. Unlike Extreme Parkour, which distills the encoder from a scandots teacher, everything is
trained by PPO (truncated backpropagation through each rollout, with HIM-PPO's recurrent mini-batches); the HIM
estimator is trained as before. Extreme Parkour's heading prediction is left out: the commands here are velocities.
"""

from __future__ import annotations

import copy
import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.models import HIMDepthActor
from rsl_rl.modules import RNN, HiddenState
from rsl_rl.utils import resolve_nn_activation, unpad_trajectories


class HIMDepthGRUActor(HIMDepthActor):
    """:class:`~rsl_rl.models.HIMDepthActor` with Extreme Parkour's recurrent depth encoder."""

    is_recurrent: bool = True

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        depth_updated_group: str = "depth_updated",
        fusion_hidden_dim: int = 128,
        rnn_hidden_dim: int = 512,
        rnn_num_layers: int = 1,
        **kwargs,
    ) -> None:
        """Initialize the HIM depth GRU actor.

        Args:
            obs: Observation dictionary from the environment.
            obs_groups: Mapping from observation sets to observation groups.
            obs_set: Observation set for this model (``"actor"``).
            output_dim: Action dimension.
            depth_updated_group: Actor observation group of shape ``(N, 1)``, 1 at the steps with a new depth frame.
            fusion_hidden_dim: Hidden layer size of the MLP merging the depth embedding with the one-step observation.
            rnn_hidden_dim: Dimension of the GRU hidden state.
            rnn_num_layers: Number of GRU layers.
            **kwargs: Forwarded to :class:`~rsl_rl.models.HIMDepthActor`. Its ``depth_latent_dim`` is the size of the
                CNN embedding, of the GRU input and of the depth latent.
        """
        # Must be set before ``super().__init__`` because it calls ``_get_obs_dim``.
        self.depth_updated_group = depth_updated_group
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        if len(self.obs_groups_2d) != 1:
            raise ValueError(f"HIMDepthGRUActor takes one 2D (depth) observation group, got {self.obs_groups_2d}.")
        self.depth_group = self.obs_groups_2d[0]

        activation = resolve_nn_activation(kwargs.get("activation", "elu"))
        self.depth_fusion = nn.Sequential(
            nn.Linear(self.depth_latent_dim + self.num_one_step_obs, fusion_hidden_dim),
            activation,
            nn.Linear(fusion_hidden_dim, self.depth_latent_dim),
        )
        self.rnn = RNN(self.depth_latent_dim, rnn_hidden_dim, rnn_num_layers, "gru")
        self.depth_output = nn.Sequential(nn.Linear(rnn_hidden_dim, self.depth_latent_dim), nn.Tanh())

    @property
    def depth_encoder(self) -> nn.Module:
        """CNN embedding of the depth frame (built by :class:`~rsl_rl.models.HIMDepthActor`)."""
        return self.depth_encoders[self.depth_group]

    def _get_obs_dim(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str) -> tuple[list[str], int]:
        """Split the actor groups as :class:`~rsl_rl.models.HIMDepthActor`, without the ``depth_updated`` group."""
        groups = [group for group in obs_groups[obs_set] if group != self.depth_updated_group]
        if len(groups) == len(obs_groups[obs_set]):
            raise ValueError(f"HIMDepthGRUActor requires the '{self.depth_updated_group}' actor observation group.")
        return super()._get_obs_dim(obs, {**obs_groups, obs_set: groups}, obs_set)

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Build the policy MLP input.

        During the rollout, ``obs`` is one step of all envs. During the update, it holds zero-padded trajectories
        ``(time, trajectory, ...)``, ``hidden_state`` is the GRU state at their starts and the result is unpadded to
        ``(time, env, ...)``.
        """
        history = obs[self.obs_groups[0]]
        vel, latent = self.estimator(history)
        current_obs = history[..., -self.num_one_step_obs :]
        parts = [current_obs, vel, latent, *(obs[group] for group in self.obs_groups[1:])]

        # GRU input at the steps with a new depth frame (zeros elsewhere: not used).
        updated = obs[self.depth_updated_group][..., 0] > 0.5
        image = obs[self.depth_group]
        gru_input = image.new_zeros(*updated.shape, self.depth_latent_dim)
        gru_input[updated] = self.depth_fusion(
            torch.cat([self.depth_encoder(image[updated]), current_obs[updated]], dim=-1)
        )

        if masks is None:
            h = self.rnn.hidden_state
            if h is None:
                h = image.new_zeros(self.rnn.rnn.num_layers, updated.shape[0], self.rnn.rnn.hidden_size)
            self.rnn.hidden_state = self._step(gru_input, updated, h)
            depth_latent = self.depth_output(self.rnn.hidden_state[-1])
            return torch.cat([*parts, depth_latent], dim=-1)

        if hidden_state is None:
            raise ValueError("Hidden states not passed to HIMDepthGRUActor during the policy update")
        h = hidden_state
        outputs = []
        for t in range(updated.shape[0]):
            h = self._step(gru_input[t], updated[t], h)
            outputs.append(h[-1])
        depth_latent = self.depth_output(torch.stack(outputs))
        return unpad_trajectories(torch.cat([*parts, depth_latent], dim=-1), masks)

    def _step(self, gru_input: torch.Tensor, updated: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """One GRU step for the envs with a new depth frame; the others keep their hidden state."""
        _, h_new = self.rnn.rnn(gru_input.unsqueeze(0), h)
        return torch.where(updated.view(1, -1, 1), h_new, h)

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
    """Inference copy of a :class:`HIMDepthGRUActor` for one robot.

    The 1D input is the concatenated 1D actor observations ``[history | extra]`` (without ``depth_updated``), the depth
    input the depth observation and ``depth_updated`` 1 when the depth frame is new.
    """

    def __init__(self, model: HIMDepthGRUActor) -> None:
        super().__init__()
        self.num_one_step_obs = model.num_one_step_obs
        self.num_vel = model.num_vel
        self.history_dim = model.history_dim
        self.num_extra = model.num_extra
        self.encoder = copy.deepcopy(model.estimator.encoder)
        self.depth_encoder = copy.deepcopy(model.depth_encoder)
        self.depth_fusion = copy.deepcopy(model.depth_fusion)
        self.rnn = copy.deepcopy(model.rnn.rnn)
        self.depth_output = copy.deepcopy(model.depth_output)
        self.mlp = copy.deepcopy(model.mlp)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()

    def step(
        self, x: torch.Tensor, depth: torch.Tensor, depth_updated: torch.Tensor, h: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        history = x[:, : self.history_dim]
        enc = self.encoder(history)
        current_obs = history[:, -self.num_one_step_obs :]
        parts = [current_obs, enc[:, : self.num_vel], enc[:, self.num_vel :]]
        if self.num_extra > 0:
            parts.append(x[:, self.history_dim :])
        gru_input = self.depth_fusion(torch.cat([self.depth_encoder(depth), current_obs], dim=-1))
        _, h_new = self.rnn(gru_input.unsqueeze(0), h)
        h = torch.where(depth_updated.view(1, -1, 1) > 0.5, h_new, h)
        parts.append(self.depth_output(h[-1]))
        return self.deterministic_output(self.mlp(torch.cat(parts, dim=-1))), h


class _TorchHIMDepthGRUActor(_HIMDepthGRUExport):
    """Exportable HIM depth GRU actor for TorchScript: ``forward(obs, depth, depth_updated)``.

    The GRU hidden state is kept inside the module; call ``reset()`` when the robot is reset.
    """

    def __init__(self, model: HIMDepthGRUActor) -> None:
        super().__init__(model)
        self.register_buffer("hidden_state", torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size))

    def forward(self, x: torch.Tensor, depth: torch.Tensor, depth_updated: torch.Tensor) -> torch.Tensor:
        actions, h = self.step(x, depth, depth_updated, self.hidden_state)
        self.hidden_state[:] = h  # type: ignore
        return actions

    @torch.jit.export
    def reset(self) -> None:
        self.hidden_state[:] = 0.0  # type: ignore


class _OnnxHIMDepthGRUActor(_HIMDepthGRUExport):
    """Exportable HIM depth GRU actor for ONNX.

    Inputs are ``obs``, the depth group, ``depth_updated`` and ``h_in``; outputs are ``actions`` and ``h_out``. Feed
    ``h_out`` back as the next ``h_in``, and zeros after a reset.
    """

    is_recurrent: bool = True

    def __init__(self, model: HIMDepthGRUActor, verbose: bool) -> None:
        super().__init__(model)
        self.verbose = verbose
        self.input_size = model.obs_dim
        self.depth_group = model.depth_group
        self.depth_updated_group = model.depth_updated_group
        self.depth_shape = (model.obs_channels_2d[0], *model.obs_dims_2d[0])

    def forward(
        self, x: torch.Tensor, depth: torch.Tensor, depth_updated: torch.Tensor, h_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.step(x, depth, depth_updated, h_in)

    def get_dummy_inputs(self) -> tuple[torch.Tensor, ...]:
        return (
            torch.zeros(1, self.input_size),
            torch.zeros(1, *self.depth_shape),
            torch.ones(1, 1),
            torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size),
        )

    @property
    def input_names(self) -> list[str]:
        return ["obs", self.depth_group, self.depth_updated_group, "h_in"]

    @property
    def output_names(self) -> list[str]:
        return ["actions", "h_out"]

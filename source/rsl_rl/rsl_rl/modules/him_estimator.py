# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Hybrid Internal Model (HIM) estimator.

This module implements the *core* HIM estimator used by the :class:`~rsl_rl.models.HIMActor`. The estimator consumes a
flattened observation history and produces:

- an explicit estimate of the base linear velocity (3-d), and
- an implicit latent embedding of the system dynamics (``num_latent``-d).

The latent embedding is trained with a self-supervised `Barlow Twins`_ objective that aligns the embedding of the
observation history with the embedding of the *next* one-step observation (the "target" view). This replaces the
contrastive/SwAV objective from the original HIM paper with a simpler, prototype-free formulation that has been found to
train more stably.

The estimator owns its own optimizer and is updated independently from the PPO actor/critic optimizer (see
:meth:`update`). The forward pass returns detached tensors so that the actor's policy gradient does not flow into the
estimator.

Reference:
    - Long et al. "Hybrid Internal Model: Learning Agile Legged Locomotion with Simulated Robot Training." (2024).

.. _Barlow Twins: https://arxiv.org/abs/2103.03230
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from rsl_rl.utils import resolve_nn_activation


class HIMEstimator(nn.Module):
    """Core HIM estimator: explicit base-velocity head + Barlow-Twins latent head."""

    def __init__(
        self,
        temporal_steps: int,
        num_one_step_obs: int,
        enc_hidden_dims: tuple[int, ...] | list[int] = (256, 128, 16),
        tar_hidden_dims: tuple[int, ...] | list[int] = (128, 64),
        activation: str = "elu",
        learning_rate: float = 1.0e-3,
        max_grad_norm: float = 10.0,
        bt_lambda: float = 5.0e-3,
        num_vel: int = 3,
        critic_vel_start: int = 0,
        critic_obs_start: int = 3,
    ) -> None:
        """Initialize the HIM estimator.

        Args:
            temporal_steps: Number of stacked one-step observations in the history (history length).
            num_one_step_obs: Dimension of a single one-step observation.
            enc_hidden_dims: Hidden dimensions of the encoder. The last entry is the latent dimension.
            tar_hidden_dims: Hidden dimensions of the target (projection) network.
            activation: Activation function name.
            learning_rate: Learning rate for the estimator's Adam optimizer.
            max_grad_norm: Gradient-norm clipping value for the estimator update.
            bt_lambda: Weight of the Barlow-Twins redundancy-reduction (off-diagonal) term.
            num_vel: Dimension of the explicit velocity estimate. Defaults to 3.
            critic_vel_start: Start index of the ground-truth base velocity inside the critic observation. The HIM Go1
                env lays out the critic observation as ``[base_lin_vel(3), one_step_obs(N), ...]`` so this defaults to
                ``0``.
            critic_obs_start: Start index of the one-step observation inside the critic observation. Defaults to ``3``
                (right after the 3-d base velocity).
        """
        super().__init__()

        activation_mod = resolve_nn_activation(activation)

        self.temporal_steps = temporal_steps
        self.num_one_step_obs = num_one_step_obs
        self.num_latent = enc_hidden_dims[-1]
        self.num_vel = num_vel
        self.max_grad_norm = max_grad_norm
        self.bt_lambda = bt_lambda
        self.critic_vel_start = critic_vel_start
        self.critic_obs_start = critic_obs_start

        # Encoder: history -> [vel(num_vel), latent(num_latent)]
        enc_input_dim = self.temporal_steps * self.num_one_step_obs
        enc_layers: list[nn.Module] = []
        for dim in enc_hidden_dims[:-1]:
            enc_layers += [nn.Linear(enc_input_dim, dim), activation_mod]
            enc_input_dim = dim
        enc_layers += [nn.Linear(enc_input_dim, self.num_latent + self.num_vel)]
        self.encoder = nn.Sequential(*enc_layers)

        # Target/projection network: next one-step obs -> latent(num_latent)
        tar_input_dim = self.num_one_step_obs
        tar_layers: list[nn.Module] = []
        for dim in tar_hidden_dims:
            tar_layers += [nn.Linear(tar_input_dim, dim), activation_mod]
            tar_input_dim = dim
        tar_layers += [nn.Linear(tar_input_dim, self.num_latent)]
        self.target = nn.Sequential(*tar_layers)

        # Optimizer (separate from the PPO optimizer)
        self.learning_rate = learning_rate
        self.optimizer = optim.Adam(self.parameters(), lr=self.learning_rate)

    def forward(self, obs_history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return detached (velocity, latent) estimates for the actor.

        Args:
            obs_history: Flattened observation history of shape ``(N, temporal_steps * num_one_step_obs)``.

        Returns:
            Tuple of detached tensors ``(vel, latent)`` with shapes ``(N, num_vel)`` and ``(N, num_latent)``.
        """
        parts = self.encoder(obs_history.detach())
        vel, latent = parts[..., : self.num_vel], parts[..., self.num_vel :]
        return vel.detach(), latent.detach()

    def update(self, obs_history: torch.Tensor, next_critic_obs: torch.Tensor, lr: float | None = None) -> tuple[float, float]:
        """Run one optimization step of the estimator.

        Args:
            obs_history: Flattened observation history (encoder input).
            next_critic_obs: Critic observation at the *next* timestep. Used to extract the ground-truth base velocity
                and the next one-step observation (the target view).
            lr: Optional learning rate to synchronize with the PPO learning-rate schedule.

        Returns:
            Tuple ``(estimation_loss, barlow_twins_loss)`` as floats for logging.
        """
        if lr is not None:
            self.learning_rate = lr
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.learning_rate

        # Ground-truth targets extracted from the next critic observation.
        vel = next_critic_obs[:, self.critic_vel_start : self.critic_vel_start + self.num_vel].detach()
        next_obs = next_critic_obs[:, self.critic_obs_start : self.critic_obs_start + self.num_one_step_obs].detach()

        # Encoder (student) and target (teacher) embeddings.
        enc_out = self.encoder(obs_history)
        pred_vel, z_s = enc_out[..., : self.num_vel], enc_out[..., self.num_vel :]
        z_t = self.target(next_obs)

        # Self-supervised latent objective + explicit velocity regression.
        bt_loss = self._barlow_twins_loss(z_s, z_t)
        estimation_loss = F.mse_loss(pred_vel, vel)
        loss = estimation_loss + bt_loss

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
        self.optimizer.step()

        return estimation_loss.item(), bt_loss.item()

    def _barlow_twins_loss(self, z_s: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        """Compute the Barlow-Twins loss between two batches of embeddings."""
        batch_size = z_s.shape[0]

        # Normalize embeddings along the batch dimension.
        z_s_norm = (z_s - z_s.mean(0)) / (z_s.std(0) + 1e-5)
        z_t_norm = (z_t - z_t.mean(0)) / (z_t.std(0) + 1e-5)

        # Cross-correlation matrix.
        cross_corr = (z_s_norm.T @ z_t_norm) / batch_size

        # Invariance term (on-diagonal) + redundancy-reduction term (off-diagonal).
        on_diag = torch.diagonal(cross_corr).add(-1).pow(2).sum()
        off_diag = self._off_diagonal(cross_corr).pow(2).sum()
        return on_diag + self.bt_lambda * off_diag

    @staticmethod
    def _off_diagonal(x: torch.Tensor) -> torch.Tensor:
        """Return a flattened view of the off-diagonal elements of a square matrix."""
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

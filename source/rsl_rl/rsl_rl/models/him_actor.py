# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Actor model for the Hybrid Internal Model (HIM) pipeline.

:class:`HIMActor` extends the standard :class:`~rsl_rl.models.MLPModel` actor. Instead of feeding the full observation
history directly to the policy MLP, it routes the history through a :class:`~rsl_rl.modules.HIMEstimator` that produces:

- an explicit base-velocity estimate (``num_vel``-d), and
- an implicit dynamics latent (``num_latent``-d).

The policy MLP then receives the concatenation of ``[current one-step observation, velocity estimate, latent]`` plus,
optionally, any direct exteroceptive observations (see below). The estimator outputs are detached, so the policy
gradient does not flow into the estimator; the estimator is trained separately by :class:`~rsl_rl.algorithms.HIMPPO`.

The *first* actor observation group is the flattened observation history, ordered oldest-first / most-recent-last (the
ordering produced by Isaac Lab's history buffer), so the *current* one-step observation is the last ``num_one_step_obs``
entries. Any *additional* actor observation groups (e.g. a current-frame height scan) are concatenated straight into
the policy MLP input, bypassing the estimator. With a single actor group there are no extras and the actor reduces to
the original "history-only" behavior.
"""

from __future__ import annotations

import copy
import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.modules import HIMEstimator, HiddenState
from rsl_rl.models.mlp_model import MLPModel


class HIMActor(MLPModel):
    """MLP actor with an embedded HIM estimator."""

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        num_one_step_obs: int = 45,
        num_vel: int = 3,
        estimator_hidden_dims: tuple[int, ...] | list[int] = (256, 128, 16),
        estimator_target_hidden_dims: tuple[int, ...] | list[int] = (128, 64),
        estimator_learning_rate: float = 1.0e-3,
        estimator_max_grad_norm: float = 10.0,
        estimator_bt_lambda: float = 5.0e-3,
    ) -> None:
        """Initialize the HIM actor.

        Args:
            obs: Observation dictionary from the environment.
            obs_groups: Mapping from observation sets to observation groups.
            obs_set: Observation set for this model (``"actor"``).
            output_dim: Action dimension.
            hidden_dims: Hidden dimensions of the policy MLP.
            activation: Activation function for the policy MLP.
            obs_normalization: Unsupported for the HIM actor (kept for interface compatibility). HIM relies on the
                environment-side observation scaling and a warning is emitted if this is set to ``True``.
            distribution_cfg: Output distribution configuration (e.g., a Gaussian).
            num_one_step_obs: Dimension of a single (one-step) observation. The actor observation must be a stacked
                history with a dimension that is an integer multiple of this value.
            num_vel: Dimension of the explicit velocity estimate produced by the estimator. Defaults to 3.
            estimator_hidden_dims: Encoder hidden dimensions of the estimator. The last entry is the latent dimension.
            estimator_target_hidden_dims: Hidden dimensions of the estimator's target/projection network.
            estimator_learning_rate: Learning rate for the estimator's own optimizer.
            estimator_max_grad_norm: Gradient-norm clipping for the estimator update.
            estimator_bt_lambda: Weight of the Barlow-Twins off-diagonal (redundancy) term.
        """
        # These must be set before ``super().__init__`` because it calls ``_get_latent_dim`` to size the MLP.
        self.num_one_step_obs = num_one_step_obs
        self.num_vel = num_vel
        self.num_latent = estimator_hidden_dims[-1]

        if obs_normalization:
            print(
                "[WARNING] HIMActor does not apply input normalization (the estimator encoder is shared between policy"
                " inference and the self-supervised update). Set `obs_normalization=False` and rely on env-side scaling."
            )
            obs_normalization = False

        super().__init__(
            obs=obs,
            obs_groups=obs_groups,
            obs_set=obs_set,
            output_dim=output_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            obs_normalization=obs_normalization,
            distribution_cfg=distribution_cfg,
        )

        # The first actor observation group is a flattened proprioceptive history (consumed by the estimator); any
        # remaining groups are exteroceptive features (e.g. a height scan) fed straight to the policy MLP, bypassing the
        # estimator. ``history_dim`` / ``num_extra`` are recorded in ``_get_obs_dim`` (called by ``super().__init__``).
        # With a single actor group ``num_extra == 0`` and this reduces to the original behavior.
        if self.history_dim % self.num_one_step_obs != 0:
            raise ValueError(
                f"HIMActor history group dimension ({self.history_dim}) is not a multiple of num_one_step_obs"
                f" ({self.num_one_step_obs}). Check that the first actor observation group is a stacked one-step history."
            )
        self.history_length = self.history_dim // self.num_one_step_obs

        # Build the estimator now that ``nn.Module`` is initialized.
        self.estimator = HIMEstimator(
            temporal_steps=self.history_length,
            num_one_step_obs=self.num_one_step_obs,
            enc_hidden_dims=estimator_hidden_dims,
            tar_hidden_dims=estimator_target_hidden_dims,
            activation=activation,
            learning_rate=estimator_learning_rate,
            max_grad_norm=estimator_max_grad_norm,
            bt_lambda=estimator_bt_lambda,
            num_vel=self.num_vel,
        )

    def _get_obs_dim(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str) -> tuple[list[str], int]:
        """Record the proprio-history vs. direct-to-MLP split, then defer to the base dimension computation.

        The first actor observation group is the stacked one-step history consumed by the estimator; any remaining
        groups are concatenated straight into the policy MLP input (they bypass the estimator). With a single actor
        group, ``num_extra == 0`` and the actor behaves exactly as before.
        """
        active_obs_groups, obs_dim = super()._get_obs_dim(obs, obs_groups, obs_set)
        self.history_dim = obs[active_obs_groups[0]].shape[-1]
        self.num_extra = obs_dim - self.history_dim
        return active_obs_groups, obs_dim

    def _get_latent_dim(self) -> int:
        """The policy MLP consumes ``[current one-step obs, velocity, latent, extra exteroceptive obs]``."""
        return self.num_one_step_obs + self.num_vel + self.num_latent + self.num_extra

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Build the policy MLP input: the estimator summary of the history plus any direct exteroceptive groups."""
        # First actor group is the flattened proprioceptive history consumed by the estimator.
        obs_history = obs[self.obs_groups[0]]
        # Estimator outputs are detached (no policy gradient into the estimator).
        vel, latent = self.estimator(obs_history)
        # Current one-step observation = most recent entry of the history (last block).
        current_obs = obs_history[:, -self.num_one_step_obs :]
        parts = [current_obs, vel, latent]
        # Remaining actor groups (e.g. a height scan) are fed straight to the MLP, bypassing the estimator.
        if len(self.obs_groups) > 1:
            parts.append(torch.cat([obs[obs_group] for obs_group in self.obs_groups[1:]], dim=-1))
        return torch.cat(parts, dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        """No-op: HIM does not use input normalization (see :meth:`__init__`)."""
        pass

    def as_jit(self) -> nn.Module:
        """Return a TorchScript-friendly inference module (estimator + policy MLP)."""
        return _TorchHIMActor(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        """Return an ONNX-export inference module (estimator + policy MLP)."""
        return _OnnxHIMActor(self, verbose)


class _TorchHIMActor(nn.Module):
    """Exportable HIM actor for TorchScript."""

    def __init__(self, model: HIMActor) -> None:
        super().__init__()
        self.num_one_step_obs = model.num_one_step_obs
        self.num_vel = model.num_vel
        # Flattened input layout is [history(history_dim) | extra(num_extra)] (groups in actor obs order).
        self.history_dim = model.history_dim
        self.num_extra = model.num_extra
        self.encoder = copy.deepcopy(model.estimator.encoder)
        self.mlp = copy.deepcopy(model.mlp)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        history = x[:, : self.history_dim]
        enc = self.encoder(history)
        vel = enc[:, : self.num_vel]
        latent = enc[:, self.num_vel :]
        current_obs = history[:, -self.num_one_step_obs :]
        mlp_input = torch.cat([current_obs, vel, latent], dim=-1)
        if self.num_extra > 0:
            mlp_input = torch.cat([mlp_input, x[:, self.history_dim :]], dim=-1)
        return self.deterministic_output(self.mlp(mlp_input))

    @torch.jit.export
    def reset(self) -> None:
        pass


class _OnnxHIMActor(nn.Module):
    """Exportable HIM actor for ONNX."""

    is_recurrent: bool = False

    def __init__(self, model: HIMActor, verbose: bool) -> None:
        super().__init__()
        self.verbose = verbose
        self.num_one_step_obs = model.num_one_step_obs
        self.num_vel = model.num_vel
        # Flattened input layout is [history(history_dim) | extra(num_extra)] (groups in actor obs order).
        self.history_dim = model.history_dim
        self.num_extra = model.num_extra
        self.encoder = copy.deepcopy(model.estimator.encoder)
        self.mlp = copy.deepcopy(model.mlp)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()
        self.input_size = model.obs_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        history = x[:, : self.history_dim]
        enc = self.encoder(history)
        vel = enc[:, : self.num_vel]
        latent = enc[:, self.num_vel :]
        current_obs = history[:, -self.num_one_step_obs :]
        mlp_input = torch.cat([current_obs, vel, latent], dim=-1)
        if self.num_extra > 0:
            mlp_input = torch.cat([mlp_input, x[:, self.history_dim :]], dim=-1)
        return self.deterministic_output(self.mlp(mlp_input))

    def get_dummy_inputs(self) -> tuple[torch.Tensor]:
        return (torch.zeros(1, self.input_size),)

    @property
    def input_names(self) -> list[str]:
        return ["obs"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]

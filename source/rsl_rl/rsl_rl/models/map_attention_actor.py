# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Actor model for the attention-based map-encoder pipeline.

:class:`MapAttentionActor` extends the standard :class:`~rsl_rl.models.MLPModel` actor. Instead of feeding the raw
observation to the policy MLP, it routes a proprioceptive query and a spatial height-scan map through a
:class:`~rsl_rl.modules.CNNDownsamplingEncoder` (Variant A) used as a *feature extractor*: a CNN downsamples the map
into key/value tokens and a cross-attention layer (proprioception as the query) fuses them into a
``[map encoding, proprioception]`` latent. The base policy MLP is then the action head over that latent. This mirrors
how :class:`~rsl_rl.models.HIMActor` uses its estimator as an embedded feature extractor while the base MLP owns the
action head and output distribution.

Observation-group contract (order matters):
    The *first* actor observation group is the proprioception (the cross-attention query), shape ``(B, d_obs)``. The
    *remaining* actor group(s) are concatenated to form the flattened map scan, shape ``(B, map_height * map_width)``,
    and reshaped to a single-channel spatial grid ``(B, 1, map_height, map_width)``. The map is fed to the CNN with
    ``in_channels=1`` (a single-channel height scan, e.g. Go1's ``height_scanner``); there is no fake-channel
    synthesis. ``map_height`` / ``map_width`` cannot be inferred from a flattened vector and must be supplied; their
    product is validated against the actual number of rays.
"""

from __future__ import annotations

import copy
import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import CNNDownsamplingEncoder, HiddenState


class MapAttentionActor(MLPModel):
    """MLP actor with an embedded attention map encoder used as a feature extractor."""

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
        d: int = 64,
        num_heads: int = 16,
        map_height: int = 11,
        map_width: int = 17,
        encoder_mlp_hidden: int = 256,
        layer_norm: bool = False,
    ) -> None:
        """Initialize the map-attention actor.

        Args:
            obs: Observation dictionary from the environment.
            obs_groups: Mapping from observation sets to observation groups.
            obs_set: Observation set for this model (``"actor"``).
            output_dim: Action dimension.
            hidden_dims: Hidden dimensions of the policy MLP (the action head).
            activation: Activation function for the policy MLP and the encoder.
            obs_normalization: Unsupported for this actor (kept for interface compatibility). Normalizing a fused
                ``[map encoding, proprioception]`` latent is ill-defined, so a warning is emitted and normalization is
                disabled if this is set to ``True`` (rely on env-side observation scaling). Mirrors
                :class:`~rsl_rl.models.HIMActor`.
            distribution_cfg: Output distribution configuration (e.g., a Gaussian).
            d: MHA/embedding dimension and CNN output channels of the map encoder. Defaults to 64.
            num_heads: Number of attention heads in the map encoder. Must divide ``d``. Defaults to 16.
            map_height: Height (rows) of the map grid the flattened scan is reshaped to.
            map_width: Width (columns) of the map grid the flattened scan is reshaped to. ``map_height * map_width``
                must equal the number of rays in the map observation group(s). The ``(B, map_dim) -> (B, 1, map_height,
                map_width)`` reshape assumes the height-scanner ``GridPatternCfg(ordering="xy")`` layout (inner index =
                x -> width, outer = y -> height), so an env using ``ordering="yx"`` must swap
                ``map_height``/``map_width``.
            encoder_mlp_hidden: Hidden width argument forwarded to the encoder. Unused for the action head (the encoder
                runs in feature-extractor mode), but kept so the encoder is configured consistently.
            layer_norm: Whether the encoder applies a LayerNorm to the map encoding. Defaults to ``False``.
        """
        # These must be set before ``super().__init__`` because it calls ``_get_latent_dim`` (and ``_get_obs_dim``) to
        # size the MLP head. ``self.proprio_dim`` / ``self.map_dim`` are recorded in ``_get_obs_dim``.
        self._d = d
        self._map_height = map_height
        self._map_width = map_width

        if obs_normalization:
            print(
                "[WARNING] MapAttentionActor does not apply input normalization (it would have to normalize a fused"
                " [map encoding, proprioception] latent, which is ill-defined). Set `obs_normalization=False` and rely"
                " on env-side scaling."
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

        # Validate the reshape now that ``self.map_dim`` is known (recorded in ``_get_obs_dim``).
        if map_height * map_width != self.map_dim:
            raise ValueError(
                f"MapAttentionActor map_height * map_width ({map_height} * {map_width} = {map_height * map_width}) does"
                f" not match the flattened map observation dimension ({self.map_dim}). Set map_height/map_width to the"
                " height scanner's grid so their product equals the number of rays."
            )

        # Build the map encoder in feature-extractor mode (no action MLP: the base ``self.mlp`` is the action head).
        # Single-channel height scan -> ``in_channels=1`` (no fake-channel synthesis).
        self.map_encoder = CNNDownsamplingEncoder(
            d_obs=self.proprio_dim,
            n_actions=output_dim,
            d=d,
            num_heads=num_heads,
            mlp_hidden=encoder_mlp_hidden,
            activation=activation,
            in_channels=1,
            layer_norm=layer_norm,
            build_action_head=False,
        )

    def _get_obs_dim(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str) -> tuple[list[str], int]:
        """Record the proprioception (query) vs. map (key/value) split, then defer to the base dimension computation.

        The first actor observation group is the proprioception consumed as the cross-attention query; any remaining
        groups are concatenated into the flattened map scan that the CNN encoder consumes.
        """
        active_obs_groups, obs_dim = super()._get_obs_dim(obs, obs_groups, obs_set)
        if len(active_obs_groups) < 2:
            raise ValueError(
                "MapAttentionActor requires at least two actor observation groups: the first is the proprioception"
                f" (query) and the rest form the map (key/value). Got {len(active_obs_groups)} group(s)."
            )
        self.proprio_dim = obs[active_obs_groups[0]].shape[-1]
        self.map_dim = obs_dim - self.proprio_dim
        return active_obs_groups, obs_dim

    def _get_latent_dim(self) -> int:
        """Return the MLP-head latent dim: the fused ``[map encoding (d), proprioception (proprio_dim)]``."""
        return self._d + self.proprio_dim

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Build the policy MLP input: the cross-attention fusion of the proprioception query and the map scan."""
        # First actor group is the proprioception query: (B, d_obs) -> (B, 1, d_obs) (n = 1 query token).
        proprio = obs[self.obs_groups[0]].unsqueeze(1)
        # Remaining actor groups form the flattened map scan: (B, map_dim) -> (B, 1, H, W) (single channel).
        map_flat = torch.cat([obs[obs_group] for obs_group in self.obs_groups[1:]], dim=-1)
        map_scans = map_flat.reshape(-1, 1, self._map_height, self._map_width)
        # Encode (CNN tokens -> cross-attention -> fuse): (B, 1, d + d_obs) -> (B, d + d_obs).
        latent = self.map_encoder.encode(map_scans, proprio)
        return latent.squeeze(1)

    def get_attention(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Return the cross-attention weights over the map tokens, for visualization (play only, never training).

        Mirrors :meth:`get_latent` but returns the attention distribution instead of the fused latent. Because the
        encoder CNN is resolution-preserving, there is one attention weight per height-scan cell, laid out row-major
        over the ``(map_height, map_width)`` grid -- attention weight ``t`` corresponds to height-scan ray ``t`` (the
        map group is fed to the encoder in the same flattened ray order it is reshaped from).

        Returns:
            Attention weights of shape ``(B, n_query=1, T = map_height * map_width)``, averaged over heads.
        """
        proprio = obs[self.obs_groups[0]].unsqueeze(1)
        map_flat = torch.cat([obs[obs_group] for obs_group in self.obs_groups[1:]], dim=-1)
        map_scans = map_flat.reshape(-1, 1, self._map_height, self._map_width)
        _, attn_weights = self.map_encoder.encode_with_attention(map_scans, proprio)
        return attn_weights

    def update_normalization(self, obs: TensorDict) -> None:
        """No-op: this actor does not use input normalization (see :meth:`__init__`)."""
        pass

    def as_jit(self) -> nn.Module:
        """Return a TorchScript-friendly inference module (map encoder + policy MLP)."""
        return _TorchMapAttentionActor(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        """Return an ONNX-export inference module (map encoder + policy MLP)."""
        return _OnnxMapAttentionActor(self, verbose)


class _TorchMapAttentionActor(nn.Module):
    """Exportable map-attention actor for TorchScript."""

    def __init__(self, model: MapAttentionActor) -> None:
        super().__init__()
        # Flattened input layout is [proprio(proprio_dim) | map(map_height * map_width)] (groups in actor obs order).
        self.proprio_dim = model.proprio_dim
        self.map_height = model._map_height
        self.map_width = model._map_width
        self.map_encoder = copy.deepcopy(model.map_encoder)
        self.mlp = copy.deepcopy(model.mlp)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proprio = x[:, : self.proprio_dim].unsqueeze(1)
        map_scans = x[:, self.proprio_dim :].reshape(-1, 1, self.map_height, self.map_width)
        latent = self.map_encoder.encode(map_scans, proprio).squeeze(1)
        return self.deterministic_output(self.mlp(latent))

    @torch.jit.export
    def reset(self) -> None:
        pass


class _OnnxMapAttentionActor(nn.Module):
    """Exportable map-attention actor for ONNX."""

    is_recurrent: bool = False

    def __init__(self, model: MapAttentionActor, verbose: bool) -> None:
        super().__init__()
        self.verbose = verbose
        # Flattened input layout is [proprio(proprio_dim) | map(map_height * map_width)] (groups in actor obs order).
        self.proprio_dim = model.proprio_dim
        self.map_height = model._map_height
        self.map_width = model._map_width
        self.map_encoder = copy.deepcopy(model.map_encoder)
        self.mlp = copy.deepcopy(model.mlp)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()
        self.input_size = model.obs_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proprio = x[:, : self.proprio_dim].unsqueeze(1)
        map_scans = x[:, self.proprio_dim :].reshape(-1, 1, self.map_height, self.map_width)
        latent = self.map_encoder.encode(map_scans, proprio).squeeze(1)
        return self.deterministic_output(self.mlp(latent))

    def get_dummy_inputs(self) -> tuple[torch.Tensor]:
        return (torch.zeros(1, self.input_size),)

    @property
    def input_names(self) -> list[str]:
        return ["obs"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]

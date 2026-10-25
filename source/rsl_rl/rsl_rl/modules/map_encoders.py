# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Attention-based map encoders for legged/humanoid locomotion policies.

This module implements two map-encoder architectures that share a common cross-attention + MLP head and differ only in
how the CNN processes the map scans:

- :class:`CNNDownsamplingEncoder` (Variant A): the full map is encoded by a resolution-preserving padded CNN and every
  spatial cell is used as an attention key/value token (``T = H * W``). The channel count is configurable via
  ``in_channels`` (3 per the paper; 1 for a single-channel height scan). The name is historical (see the class doc).
- :class:`MapFeaturesEncoder` (Variant B): only the height channel is passed through a (resolution-preserving) CNN and
  the raw 3-channel map is concatenated back, so the full spatial resolution is retained.

Both encoders map ``(map_scans, proprioception)`` to ``actions`` and are therefore actor bodies. They additionally
expose ``encode(map_scans, proprioception) -> latent`` (the fused ``[map encoding, proprioception]`` before the action
MLP), so a model can reuse the CNN + cross-attention as a feature extractor and own the action head itself (see
``build_action_head`` and :class:`~rsl_rl.models.MapAttentionActor`).

Convention:
    ``map_scans`` is channel-first ``(B, in_channels, H, W)``. The source figures label the map ``H x W x 3``
    (channel-last), so callers must permute their tensors to channel-first before passing them in.

Reference:
    Map-encoder architectures from a legged/humanoid locomotion paper (``d=64``, ``h=16`` heads, ``n=1`` query token).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.utils import resolve_nn_activation


class _CrossAttnHead(nn.Module):
    """Shared cross-attention + MLP head mapping (map features, proprioception) to actions.

    The proprioception is linearly projected to a query of embedding dimension ``d``. Map features act as the
    key/value. The attention output (the "map encoding") is concatenated with the raw proprioception and passed through
    an MLP to produce actions. The query sequence length ``n`` is kept general, so the head works for ``n == 1`` and
    ``n > 1``.
    """

    def __init__(
        self,
        d: int,
        d_obs: int,
        n_actions: int,
        num_heads: int,
        mlp_hidden: int,
        activation: str,
        layer_norm: bool,
        build_action_head: bool = True,
    ) -> None:
        """Initialize the cross-attention head.

        Args:
            d: MHA/embedding dimension (and the key/value feature dimension produced by the CNN branch).
            d_obs: Proprioception feature dimension.
            n_actions: Action (output) dimension.
            num_heads: Number of attention heads. Must divide ``d``.
            mlp_hidden: Hidden width of the action MLP.
            activation: Activation function name (resolved via :func:`rsl_rl.utils.resolve_nn_activation`).
            layer_norm: Whether to apply a :class:`~torch.nn.LayerNorm` to the map encoding before the MLP. The paper
                does not specify this, so it defaults to off in the public encoders.
            build_action_head: Whether to build the action MLP. When ``False`` the head is a pure feature extractor:
                :meth:`encode` returns the fused ``[map encoding, proprioception]`` latent and :meth:`forward` raises
                (the caller is expected to own the action head). Defaults to ``True`` (full encoder behavior).
        """
        super().__init__()

        # Query projection: proprioception (B, n, d_obs) -> query (B, n, d).
        self.query = nn.Linear(d_obs, d)
        # Cross-attention: query attends over the map feature tokens (key/value).
        self.attention = nn.MultiheadAttention(embed_dim=d, num_heads=num_heads, batch_first=True)
        # Optional normalization of the attention output (gated, off by default per spec).
        self.norm = nn.LayerNorm(d) if layer_norm else nn.Identity()
        # Latent dimensionality of the fused [map encoding, raw proprioception] returned by ``encode``.
        self.latent_dim = d + d_obs
        # Action MLP over the concatenation of [map encoding, raw proprioception]. Optional: when disabled the head is a
        # feature extractor and the caller (e.g. a MapAttentionActor) owns the action head.
        if build_action_head:
            self.mlp: nn.Module = nn.Sequential(
                nn.Linear(self.latent_dim, mlp_hidden),
                resolve_nn_activation(activation),
                nn.Linear(mlp_hidden, n_actions),
            )
        else:
            self.mlp = None  # type: ignore[assignment]

    def encode(self, map_features: torch.Tensor, proprioception: torch.Tensor) -> torch.Tensor:
        """Fuse map features and proprioception into the pre-action latent.

        Args:
            map_features: Map feature tokens (key/value) of shape ``(B, T, d)``.
            proprioception: Proprioception of shape ``(B, n, d_obs)``.

        Returns:
            The fused latent ``[map encoding, proprioception]`` of shape ``(B, n, d + d_obs)``.
        """
        query = self.query(proprioception)
        map_encoding, _ = self.attention(query, map_features, map_features)
        map_encoding = self.norm(map_encoding)
        return torch.cat([map_encoding, proprioception], dim=-1)

    def encode_with_attention(
        self, map_features: torch.Tensor, proprioception: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Like :meth:`encode`, but also returns the cross-attention weights (for visualization only).

        Args:
            map_features: Map feature tokens (key/value) of shape ``(B, T, d)``.
            proprioception: Proprioception of shape ``(B, n, d_obs)``.

        Returns:
            latent: the fused ``[map encoding, proprioception]`` of shape ``(B, n, d + d_obs)`` (identical to
                :meth:`encode`).
            attn_weights: the cross-attention weights of shape ``(B, n, T)``, averaged over heads -- how much each
                query token attends to each map token.
        """
        query = self.query(proprioception)
        map_encoding, attn_weights = self.attention(
            query, map_features, map_features, need_weights=True, average_attn_weights=True
        )
        map_encoding = self.norm(map_encoding)
        latent = torch.cat([map_encoding, proprioception], dim=-1)
        return latent, attn_weights

    def forward(self, map_features: torch.Tensor, proprioception: torch.Tensor) -> torch.Tensor:
        """Produce actions from map features and proprioception.

        Args:
            map_features: Map feature tokens (key/value) of shape ``(B, T, d)``.
            proprioception: Proprioception of shape ``(B, n, d_obs)``.

        Returns:
            Actions of shape ``(B, n, n_actions)``.

        Raises:
            RuntimeError: If the head was built with ``build_action_head=False`` (feature-extractor mode); call
                :meth:`encode` instead and supply your own action head.
        """
        if self.mlp is None:
            raise RuntimeError(
                "_CrossAttnHead was built with build_action_head=False (feature-extractor mode). Use encode() to obtain"
                " the fused latent and apply your own action head."
            )
        return self.mlp(self.encode(map_features, proprioception))


class CNNDownsamplingEncoder(nn.Module):
    """Variant A map encoder: encode the full map with a resolution-preserving CNN, then cross-attend.

    The map scan is passed through a two-layer padded CNN (``kernel=5, stride=1, padding=2`` per layer, AME-style with
    ReLU + BatchNorm) that preserves the spatial dimensions. Every map cell becomes an attention key/value token with
    its grid position intact (``T = H * W``; e.g. Go1's 11 x 17 scan -> 187 tokens).

    Note: the class name is historical — the original implementation used valid (unpadded) convolutions that shrank an
    11 x 17 scan to a 1 x 7 line (7 near-global tokens), which starves the cross-attention of spatial choices. The CNN
    now preserves resolution; the name is kept to avoid breaking configs that reference it.
    """

    def __init__(
        self,
        d_obs: int,
        n_actions: int,
        d: int = 64,  # MHA/embedding dimension (paper value).
        num_heads: int = 16,  # number of attention heads; must divide d (paper value).
        mlp_hidden: int = 256,  # action MLP hidden width (not specified by the paper).
        activation: str = "elu",  # activation between conv/linear layers (house default).
        layer_norm: bool = False,  # optional LayerNorm on the map encoding (off per spec).
        in_channels: int = 3,  # number of map channels (3 per the paper; 1 for a single-channel height scan).
        build_action_head: bool = True,  # build the action MLP; set False to use the encoder as a feature extractor.
    ) -> None:
        """Initialize the downsampling map encoder.

        Args:
            d_obs: Proprioception feature dimension (robot-specific; not given by the paper).
            n_actions: Action (output) dimension.
            d: MHA/embedding dimension and CNN output channels. Defaults to 64.
            num_heads: Number of attention heads. Must divide ``d``. Defaults to 16.
            mlp_hidden: Hidden width of the action MLP. Defaults to 256.
            activation: Activation function name. Defaults to ``"elu"``.
            layer_norm: Whether to apply a LayerNorm to the map encoding. Defaults to ``False``.
            in_channels: Number of input map channels fed to the first convolution. The paper assumes a 3-channel map
                (``in_channels=3``); a single-channel height scan (e.g. Go1's ``height_scanner``) passes
                ``in_channels=1`` with no fake-channel synthesis. Defaults to 3.
            build_action_head: Whether to build the action MLP. When ``False`` the encoder is a pure feature extractor:
                use :meth:`encode` to obtain the fused latent and supply your own action head; :meth:`forward` then
                raises. Defaults to ``True`` (full encoder behavior).
        """
        super().__init__()

        # Resolution-preserving CNN (AME-style): padded stride-1 convolutions keep the full H x W grid, so every map
        # cell remains an attention token with its spatial identity intact (T = H * W; 11 x 17 scan -> 187 tokens).
        # The previous valid k5/k7 convolutions collapsed an 11 x 17 scan to a 1 x 7 line (7 near-global tokens),
        # destroying the lateral axis and leaving the cross-attention nothing spatial to select over. Mirrors the AME
        # ``ActorCriticEncoder`` non-downsampling CNN (Conv k5 p2 -> ReLU -> BN -> Conv k5 p2 -> ReLU -> BN).
        # BatchNorm is safe here: the runner keeps the model in train mode for the whole learn() loop (eval mode is
        # only entered for inference/export), and rollout/update batches are large.
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.BatchNorm2d(16),
            nn.Conv2d(16, d, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.BatchNorm2d(d),
        )
        self.head = _CrossAttnHead(
            d=d,
            d_obs=d_obs,
            n_actions=n_actions,
            num_heads=num_heads,
            mlp_hidden=mlp_hidden,
            activation=activation,
            layer_norm=layer_norm,
            build_action_head=build_action_head,
        )

    @property
    def latent_dim(self) -> int:
        """Dimensionality of the fused ``[map encoding, proprioception]`` latent returned by :meth:`encode`."""
        return self.head.latent_dim

    def encode(self, map_scans: torch.Tensor, proprioception: torch.Tensor) -> torch.Tensor:
        """Encode the map into the fused pre-action latent (CNN tokens -> cross-attention -> fuse with proprio).

        Args:
            map_scans: Channel-first map scans of shape ``(B, in_channels, H, W)``.
            proprioception: Proprioception of shape ``(B, n, d_obs)``.

        Returns:
            The fused latent of shape ``(B, n, d + d_obs)``.
        """
        # (B, in_channels, H, W) -> (B, d, H', W') -> (B, T, d) with T = H' * W'.
        feat = self.cnn(map_scans)
        map_features = feat.flatten(2).transpose(1, 2)
        return self.head.encode(map_features, proprioception)

    def encode_with_attention(
        self, map_scans: torch.Tensor, proprioception: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode the map and also return the cross-attention weights over the map tokens (visualization only).

        Args:
            map_scans: Channel-first map scans of shape ``(B, in_channels, H, W)``.
            proprioception: Proprioception of shape ``(B, n, d_obs)``.

        Returns:
            latent: fused ``[map encoding, proprioception]`` of shape ``(B, n, d + d_obs)``.
            attn_weights: cross-attention weights of shape ``(B, n, T)`` with ``T = H * W``. Because the CNN is
                resolution-preserving, there is exactly one weight per map cell, laid out row-major over the
                ``(H, W)`` grid (weight index ``t`` -> grid cell ``(t // W, t % W)``).
        """
        feat = self.cnn(map_scans)
        map_features = feat.flatten(2).transpose(1, 2)
        return self.head.encode_with_attention(map_features, proprioception)

    def forward(self, map_scans: torch.Tensor, proprioception: torch.Tensor) -> torch.Tensor:
        """Encode the map and produce actions.

        Args:
            map_scans: Channel-first map scans of shape ``(B, in_channels, H, W)``.
            proprioception: Proprioception of shape ``(B, n, d_obs)``.

        Returns:
            Actions of shape ``(B, n, n_actions)``.

        Raises:
            RuntimeError: If built with ``build_action_head=False`` (feature-extractor mode); call :meth:`encode`.
        """
        # (B, in_channels, H, W) -> (B, d, H', W') -> (B, T, d) with T = H' * W'.
        feat = self.cnn(map_scans)
        map_features = feat.flatten(2).transpose(1, 2)
        return self.head(map_features, proprioception)


class MapFeaturesEncoder(nn.Module):
    """Variant B map encoder: CNN on the height channel only, concatenated with the raw map.

    The full spatial resolution is preserved. Only the height channel is passed through a resolution-preserving CNN
    (``kernel=3, padding=1``) that outputs ``d - 3`` channels; the raw 3-channel map is concatenated back to form
    ``d``-dimensional feature tokens (``T = L * W``). This requires ``d > 3`` to leave room for the raw channels.
    """

    def __init__(
        self,
        d_obs: int,
        n_actions: int,
        d: int = 64,  # MHA/embedding dimension (paper value).
        num_heads: int = 16,  # number of attention heads; must divide d (paper value).
        mlp_hidden: int = 256,  # action MLP hidden width (not specified by the paper).
        cnn_kernel: int = 3,  # CNN kernel size (not specified by the paper); padded to preserve resolution.
        height_channel: int = 0,  # index of the height channel within the 3-channel map.
        activation: str = "elu",  # activation between conv/linear layers (house default).
        layer_norm: bool = False,  # optional LayerNorm on the map encoding (off per spec).
    ) -> None:
        """Initialize the map-features encoder.

        Args:
            d_obs: Proprioception feature dimension (robot-specific; not given by the paper).
            n_actions: Action (output) dimension.
            d: MHA/embedding dimension. Must be greater than 3. Defaults to 64.
            num_heads: Number of attention heads. Must divide ``d``. Defaults to 16.
            mlp_hidden: Hidden width of the action MLP. Defaults to 256.
            cnn_kernel: CNN kernel size. The padding is ``cnn_kernel // 2`` to preserve spatial resolution (use an odd
                kernel). Defaults to 3.
            height_channel: Index of the height channel within the 3-channel map. Defaults to 0.
            activation: Activation function name. Defaults to ``"elu"``.
            layer_norm: Whether to apply a LayerNorm to the map encoding. Defaults to ``False``.

        Raises:
            ValueError: If ``d <= 3`` (no room for the 3 raw channels).
        """
        super().__init__()

        if d <= 3:
            raise ValueError(f"MapFeaturesEncoder requires d > 3 to leave room for the 3 raw channels, got d={d}.")

        self.height_channel = height_channel
        # Resolution-preserving CNN on the height channel only: (B, 1, L, W) -> (B, d - 3, L, W).
        padding = cnn_kernel // 2
        self.cnn = nn.Sequential(
            nn.Conv2d(1, d - 3, kernel_size=cnn_kernel, stride=1, padding=padding),
            resolve_nn_activation(activation),
            nn.Conv2d(d - 3, d - 3, kernel_size=cnn_kernel, stride=1, padding=padding),
            resolve_nn_activation(activation),
        )
        self.head = _CrossAttnHead(
            d=d,
            d_obs=d_obs,
            n_actions=n_actions,
            num_heads=num_heads,
            mlp_hidden=mlp_hidden,
            activation=activation,
            layer_norm=layer_norm,
        )

    def forward(self, map_scans: torch.Tensor, proprioception: torch.Tensor) -> torch.Tensor:
        """Encode the map and produce actions.

        Args:
            map_scans: Channel-first map scans of shape ``(B, 3, L, W)``.
            proprioception: Proprioception of shape ``(B, n, d_obs)``.

        Returns:
            Actions of shape ``(B, n, n_actions)``.
        """
        # CNN on the height channel only: (B, 1, L, W) -> (B, d - 3, L, W) -> (B, L * W, d - 3).
        height = map_scans[:, self.height_channel : self.height_channel + 1]
        cnn_out = self.cnn(height).flatten(2).transpose(1, 2)
        # Raw 3-channel map flattened to tokens: (B, 3, L, W) -> (B, L * W, 3).
        raw = map_scans.flatten(2).transpose(1, 2)
        # Concatenate along the feature dimension to form d-dimensional tokens (T = L * W).
        map_features = torch.cat([raw, cnn_out], dim=-1)
        return self.head(map_features, proprioception)


if __name__ == "__main__":
    # Shape-check block per the spec's acceptance criteria.
    batch = 4
    obs_dim = 32
    num_actions = 12
    proprio = torch.randn(batch, 1, obs_dim)  # n = 1 query token.

    # Variant A, ANYmal-D 26x16: resolution preserved -> T = 416 tokens.
    anymal_a = CNNDownsamplingEncoder(d_obs=obs_dim, n_actions=num_actions, d=64, num_heads=16)
    out = anymal_a(torch.randn(batch, 3, 26, 16), proprio)
    print("Variant A ANYmal-D (26x16), T=416:", tuple(out.shape))

    # Variant A, Go1 11x17 single-channel scan: resolution preserved -> T = 187 tokens.
    go1_a = CNNDownsamplingEncoder(d_obs=obs_dim, n_actions=num_actions, d=64, num_heads=16, in_channels=1)
    out = go1_a(torch.randn(batch, 1, 11, 17), proprio)
    print("Variant A Go1 (11x17, 1ch), T=187:", tuple(out.shape))

    # Variant B, ANYmal-D 26x16: resolution preserved -> T = L * W = 416 tokens.
    anymal_b = MapFeaturesEncoder(d_obs=obs_dim, n_actions=num_actions, d=64, num_heads=16)
    out = anymal_b(torch.randn(batch, 3, 26, 16), proprio)
    print("Variant B ANYmal-D (26x16), T=416:", tuple(out.shape))

    # Variant B must reject d <= 3.
    try:
        MapFeaturesEncoder(d_obs=obs_dim, n_actions=num_actions, d=3)
    except ValueError as err:
        print("Variant B d<=3 raised ValueError:", err)

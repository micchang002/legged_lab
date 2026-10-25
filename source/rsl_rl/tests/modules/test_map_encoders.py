# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the attention-based map encoders."""

import torch

import pytest

from rsl_rl.modules.map_encoders import CNNDownsamplingEncoder, MapFeaturesEncoder

BATCH = 4
D_OBS = 32
N_ACTIONS = 12


class TestCNNDownsamplingEncoder:
    """Tests for ``CNNDownsamplingEncoder`` (Variant A)."""

    @pytest.mark.parametrize(("height", "width"), [(26, 16), (17, 11)])
    def test_output_shape(self, height: int, width: int) -> None:
        """Output should be (B, n, n_actions) for ANYmal-D (26x16) and GR-1 (17x11, T=7)."""
        encoder = CNNDownsamplingEncoder(d_obs=D_OBS, n_actions=N_ACTIONS, d=64, num_heads=16)
        map_scans = torch.randn(BATCH, 3, height, width)
        proprioception = torch.randn(BATCH, 1, D_OBS)

        out = encoder(map_scans, proprioception)
        assert tuple(out.shape) == (BATCH, 1, N_ACTIONS)

    def test_general_query_length(self) -> None:
        """The query sequence length n should be kept general (n > 1 must also work)."""
        encoder = CNNDownsamplingEncoder(d_obs=D_OBS, n_actions=N_ACTIONS, d=64, num_heads=16)
        out = encoder(torch.randn(BATCH, 3, 26, 16), torch.randn(BATCH, 5, D_OBS))
        assert tuple(out.shape) == (BATCH, 5, N_ACTIONS)

    @pytest.mark.parametrize(("height", "width", "expected_t"), [(26, 16, 96), (17, 11, 7)])
    def test_token_count(self, height: int, width: int, expected_t: int) -> None:
        """The CNN-downsampled K/V sequence length must equal T = H' * W' (96 for 26x16, 7 for 17x11)."""
        encoder = CNNDownsamplingEncoder(d_obs=D_OBS, n_actions=N_ACTIONS, d=64, num_heads=16)
        key_lengths: list[int] = []
        # Capture the key sequence length seen by the attention (key is the 2nd positional arg).
        handle = encoder.head.attention.register_forward_pre_hook(
            lambda _module, args: key_lengths.append(args[1].shape[1])
        )
        try:
            encoder(torch.randn(BATCH, 3, height, width), torch.randn(BATCH, 1, D_OBS))
        finally:
            handle.remove()
        assert key_lengths == [expected_t]

    def test_gradient_flow(self) -> None:
        """A backward pass should produce finite gradients for the query Linear and a conv weight."""
        encoder = CNNDownsamplingEncoder(d_obs=D_OBS, n_actions=N_ACTIONS, d=64, num_heads=16)
        out = encoder(torch.randn(BATCH, 3, 26, 16), torch.randn(BATCH, 1, D_OBS))
        out.sum().backward()

        query_grad = encoder.head.query.weight.grad
        conv_grad = encoder.cnn[0].weight.grad
        assert query_grad is not None and torch.isfinite(query_grad).all()
        assert conv_grad is not None and torch.isfinite(conv_grad).all()

    @pytest.mark.parametrize("in_channels", [3, 1])
    def test_feature_extractor_mode(self, in_channels: int) -> None:
        """Feature-extractor mode (incl. in_channels=1): encode returns the fused latent and forward raises."""
        d = 64
        encoder = CNNDownsamplingEncoder(
            d_obs=D_OBS, n_actions=N_ACTIONS, d=d, num_heads=16, in_channels=in_channels, build_action_head=False
        )
        map_scans = torch.randn(BATCH, in_channels, 26, 16)
        proprioception = torch.randn(BATCH, 1, D_OBS)

        latent = encoder.encode(map_scans, proprioception)
        assert tuple(latent.shape) == (BATCH, 1, d + D_OBS)
        assert encoder.latent_dim == d + D_OBS

        with pytest.raises(RuntimeError):
            encoder(map_scans, proprioception)


class TestMapFeaturesEncoder:
    """Tests for ``MapFeaturesEncoder`` (Variant B)."""

    def test_output_shape(self) -> None:
        """Output should be (B, n, n_actions) for ANYmal-D (26x16) with T = L * W = 416 tokens."""
        encoder = MapFeaturesEncoder(d_obs=D_OBS, n_actions=N_ACTIONS, d=64, num_heads=16)
        out = encoder(torch.randn(BATCH, 3, 26, 16), torch.randn(BATCH, 1, D_OBS))
        assert tuple(out.shape) == (BATCH, 1, N_ACTIONS)

    @pytest.mark.parametrize("d", [1, 3])
    def test_raises_when_d_not_greater_than_three(self, d: int) -> None:
        """Construction must fail for d <= 3 (no room for the 3 raw channels)."""
        with pytest.raises(ValueError, match="d > 3"):
            MapFeaturesEncoder(d_obs=D_OBS, n_actions=N_ACTIONS, d=d)

    def test_token_count(self) -> None:
        """The resolution-preserving K/V sequence length must equal T = L * W (26 * 16 = 416)."""
        encoder = MapFeaturesEncoder(d_obs=D_OBS, n_actions=N_ACTIONS, d=64, num_heads=16)
        key_lengths: list[int] = []
        # Capture the key sequence length seen by the attention (key is the 2nd positional arg).
        handle = encoder.head.attention.register_forward_pre_hook(
            lambda _module, args: key_lengths.append(args[1].shape[1])
        )
        try:
            encoder(torch.randn(BATCH, 3, 26, 16), torch.randn(BATCH, 1, D_OBS))
        finally:
            handle.remove()
        assert key_lengths == [26 * 16]

    def test_gradient_flow(self) -> None:
        """A backward pass should produce finite gradients for the query Linear and a conv weight."""
        encoder = MapFeaturesEncoder(d_obs=D_OBS, n_actions=N_ACTIONS, d=64, num_heads=16)
        out = encoder(torch.randn(BATCH, 3, 26, 16), torch.randn(BATCH, 1, D_OBS))
        out.sum().backward()

        query_grad = encoder.head.query.weight.grad
        conv_grad = encoder.cnn[0].weight.grad
        assert query_grad is not None and torch.isfinite(query_grad).all()
        assert conv_grad is not None and torch.isfinite(conv_grad).all()

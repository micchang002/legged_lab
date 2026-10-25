# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the MapAttentionActor."""

from __future__ import annotations

import tempfile
import torch
from tensordict import TensorDict

import onnx
import pytest

from rsl_rl.models import MapAttentionActor

NUM_ENVS = 4
OBS_DIM = 32
NUM_ACTIONS = 12
MAP_HEIGHT = 11
MAP_WIDTH = 17
MAP_DIM = MAP_HEIGHT * MAP_WIDTH  # 187 rays (Go1 height_scanner grid).
OBS_GROUPS = {"actor": ["policy", "map"], "critic": ["policy"]}
LATENT_DIM = 64 + OBS_DIM  # encoder embedding dim d + proprioception dim.

CUDA_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _make_obs(num_envs: int, device: str = "cpu") -> TensorDict:
    """Create an observation TensorDict with proprioception (`policy`) and a flattened map (`map`)."""
    return TensorDict(
        {
            "policy": torch.randn(num_envs, OBS_DIM, device=device),
            "map": torch.randn(num_envs, MAP_DIM, device=device),
        },
        batch_size=[num_envs],
        device=device,
    )


def _make_actor(device: str = "cpu", **kwargs: object) -> tuple[MapAttentionActor, TensorDict]:
    """Create a MapAttentionActor and matching observations for testing."""
    obs = _make_obs(NUM_ENVS, device=device)
    defaults: dict[str, object] = {
        "hidden_dims": [32, 32],
        "activation": "elu",
        "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
        "d": 64,
        "num_heads": 16,
        "map_height": MAP_HEIGHT,
        "map_width": MAP_WIDTH,
    }
    defaults.update(kwargs)
    model = MapAttentionActor(obs, OBS_GROUPS, "actor", NUM_ACTIONS, **defaults).to(device)
    return model, obs


class TestMapAttentionActorModes:
    """Tests for forward-pass behavior and latent construction."""

    @pytest.mark.parametrize("device", CUDA_DEVICES)
    def test_deterministic_forward_shape(self, device: str) -> None:
        """Deterministic forward() should return (B, output_dim)."""
        actor, obs = _make_actor(device=device)
        actor.eval()
        output = actor(obs)
        assert tuple(output.shape) == (NUM_ENVS, NUM_ACTIONS)
        assert output.device.type == device

    @pytest.mark.parametrize("device", CUDA_DEVICES)
    def test_stochastic_forward_shape(self, device: str) -> None:
        """Stochastic forward() should return (B, output_dim) and differ from the mean."""
        actor, obs = _make_actor(device=device)
        torch.manual_seed(42)
        stochastic_output = actor(obs, stochastic_output=True)
        det_output = actor(obs, stochastic_output=False)
        assert tuple(stochastic_output.shape) == (NUM_ENVS, NUM_ACTIONS)
        assert not torch.allclose(stochastic_output, det_output, atol=1e-6)

    @pytest.mark.parametrize("device", CUDA_DEVICES)
    def test_get_latent_shape(self, device: str) -> None:
        """get_latent should return the fused [map encoding, proprioception] latent of shape (B, d + d_obs)."""
        actor, obs = _make_actor(device=device)
        latent = actor.get_latent(obs)
        assert tuple(latent.shape) == (NUM_ENVS, LATENT_DIM)
        assert actor._get_latent_dim() == LATENT_DIM
        assert actor.proprio_dim == OBS_DIM
        assert actor.map_dim == MAP_DIM

    def test_deterministic_returns_mean(self) -> None:
        """forward() should return the distribution mean."""
        actor, obs = _make_actor()
        actor.eval()
        det_output = actor(obs)
        actor(obs, stochastic_output=True)
        assert torch.allclose(det_output, actor.output_mean, atol=1e-6)


class TestMapAttentionActorDistribution:
    """Tests for the distribution properties PPO relies on."""

    def test_distribution_properties(self) -> None:
        """The actor should expose mean/std/entropy with the expected shapes."""
        actor, obs = _make_actor()
        actor(obs, stochastic_output=True)
        assert tuple(actor.output_mean.shape) == (NUM_ENVS, NUM_ACTIONS)
        assert tuple(actor.output_std.shape) == (NUM_ENVS, NUM_ACTIONS)
        assert tuple(actor.output_entropy.shape) == (NUM_ENVS,)

    def test_log_prob_and_kl(self) -> None:
        """get_output_log_prob and get_kl_divergence should run with PPO-shaped inputs."""
        actor, obs = _make_actor()
        actor(obs, stochastic_output=True)
        actions = actor.distribution.sample().detach()
        old_params = actor.output_distribution_params
        log_prob = actor.get_output_log_prob(actions)
        assert tuple(log_prob.shape) == (NUM_ENVS,)

        actor(obs, stochastic_output=True)
        new_params = actor.output_distribution_params
        kl = actor.get_kl_divergence(old_params, new_params)
        assert tuple(kl.shape) == (NUM_ENVS,)

    def test_gradient_flows_into_encoder(self) -> None:
        """A backward pass through the log-prob (PPO path) should produce finite encoder gradients."""
        actor, obs = _make_actor()
        actor(obs, stochastic_output=True)
        actions = actor.distribution.sample().detach()
        loss = -actor.get_output_log_prob(actions).mean()
        loss.backward()

        query_grad = actor.map_encoder.head.query.weight.grad
        conv_grad = actor.map_encoder.cnn[0].weight.grad
        assert query_grad is not None and torch.isfinite(query_grad).all()
        assert conv_grad is not None and torch.isfinite(conv_grad).all()

    def test_update_normalization_runs(self) -> None:
        """update_normalization is a no-op (input normalization is disabled) but must run cleanly."""
        actor, obs = _make_actor()
        before = actor(obs).detach().clone()
        actor.update_normalization(obs)
        after = actor(obs).detach()
        assert torch.allclose(before, after)


class TestMapAttentionActorNormalization:
    """Tests for the obs_normalization handling (forced off, like HIMActor)."""

    def test_obs_normalization_forced_off(self) -> None:
        """Passing obs_normalization=True should warn and disable normalization (Identity normalizer)."""
        actor, _ = _make_actor(obs_normalization=True)
        assert actor.obs_normalization is False
        assert isinstance(actor.obs_normalizer, torch.nn.Identity)


class TestMapAttentionActorValidation:
    """Tests for the observation-group and grid-shape validation."""

    def test_map_dim_mismatch_raises(self) -> None:
        """map_height * map_width != map_dim must raise a clear ValueError."""
        with pytest.raises(ValueError, match="does not match the flattened map"):
            _make_actor(map_height=MAP_HEIGHT, map_width=MAP_WIDTH - 1)

    def test_requires_two_groups(self) -> None:
        """A single actor group (no map) must raise a ValueError."""
        obs = TensorDict({"policy": torch.randn(NUM_ENVS, OBS_DIM)}, batch_size=[NUM_ENVS])
        with pytest.raises(ValueError, match="at least two actor observation groups"):
            MapAttentionActor(
                obs,
                {"actor": ["policy"], "critic": ["policy"]},
                "actor",
                NUM_ACTIONS,
                hidden_dims=[32],
                activation="elu",
                distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
                map_height=MAP_HEIGHT,
                map_width=MAP_WIDTH,
            )


class TestMapAttentionActorExport:
    """Tests for JIT and ONNX export fidelity (cross-attention must survive export)."""

    @pytest.mark.parametrize("device", CUDA_DEVICES)
    def test_jit_export_matches(self, device: str) -> None:
        """JIT-scripted export should run and match the deterministic forward."""
        actor, obs = _make_actor(device=device)
        actor.eval()
        original_output = actor(obs).detach()

        jit_model = torch.jit.script(actor.as_jit())
        obs_concat = torch.cat([obs[g] for g in actor.obs_groups], dim=-1)
        jit_output = jit_model(obs_concat)

        assert torch.allclose(original_output, jit_output, atol=1e-5), "JIT export should match the original output"

    @pytest.mark.filterwarnings("ignore:.*legacy TorchScript.*:DeprecationWarning")
    @pytest.mark.filterwarnings("ignore:.*will be removed.*:DeprecationWarning")
    def test_onnx_export_model(self) -> None:
        """ONNX-exported actor should be a valid ONNX graph with the expected I/O names."""
        actor, _obs = _make_actor()
        actor.eval()

        onnx_model = actor.as_onnx(verbose=False)
        onnx_model.eval()

        with tempfile.NamedTemporaryFile(suffix=".onnx") as f:
            torch.onnx.export(
                onnx_model,
                onnx_model.get_dummy_inputs(),
                f.name,
                export_params=True,
                opset_version=18,
                input_names=onnx_model.input_names,
                output_names=onnx_model.output_names,
            )
            loaded = onnx.load(f.name)
            onnx.checker.check_model(loaded)

            assert [i.name for i in loaded.graph.input] == ["obs"]
            assert [o.name for o in loaded.graph.output] == ["actions"]

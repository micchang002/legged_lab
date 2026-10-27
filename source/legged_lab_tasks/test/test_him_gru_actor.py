# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks of the HIM depth GRU actor with the installed HIM-PPO (no simulator required)."""

import importlib.util
from pathlib import Path

import pytest
import torch
from rsl_rl.algorithms import HIMPPO
from rsl_rl.models import MLPModel
from rsl_rl.storage import HIMRolloutStorage
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict

NUM_ENVS, NUM_STEPS, NUM_MINI_BATCHES = 6, 8, 2
DEPTH_SHAPE = (2, 12, 16)


@pytest.fixture(scope="module")
def actor_class():
    # Import the module alone, without executing the package's Gym registrations.
    path = Path(__file__).parents[1] / "legged_lab_tasks" / "rl" / "him_gru_actor.py"
    spec = importlib.util.spec_from_file_location("_him_gru_actor_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.HIMDepthGRUActor


def random_obs(n=NUM_ENVS):
    return TensorDict(
        {
            "policy": torch.randn(n, 12),
            "extra": torch.randn(n, 3),
            "depth": torch.rand(n, *DEPTH_SHAPE),
            "critic": torch.randn(n, 9),
        },
        batch_size=[n],
    )


def build_actor(actor_class, obs):
    torch.manual_seed(3)
    return actor_class(
        obs,
        {"actor": ["policy", "extra", "depth"], "critic": ["critic"]},
        "actor",
        2,
        hidden_dims=[16],
        num_one_step_obs=6,
        estimator_hidden_dims=[16, 4],
        estimator_target_hidden_dims=[8],
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
        cnn_cfg={"output_channels": [4], "kernel_size": [3], "stride": [2], "flatten": True},
        depth_latent_dim=5,
        rnn_hidden_dim=7,
    )


def build_algorithm(actor_class):
    obs = random_obs()
    groups = {"actor": ["policy", "extra", "depth"], "critic": ["critic"]}
    actor = build_actor(actor_class, obs)
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=[16])
    storage = HIMRolloutStorage("rl", NUM_ENVS, NUM_STEPS, obs, [2], 9, "cpu")
    alg = HIMPPO(
        actor,
        critic,
        storage,
        critic_obs_groups=["critic"],
        num_learning_epochs=2,
        num_mini_batches=NUM_MINI_BATCHES,
        learning_rate=1e-3,
        schedule="fixed",
        device="cpu",
    )
    return alg, obs


def collect_rollout(alg, obs):
    """Roll out with resets of some envs mid-rollout, so the update sees several trajectories per env."""
    with torch.inference_mode():
        for step in range(NUM_STEPS):
            alg.act(obs)
            obs = random_obs()
            dones = torch.zeros(NUM_ENVS)
            dones[step % NUM_ENVS] = float(step % 3 == 1)
            alg.process_env_step(obs, torch.randn(NUM_ENVS), dones, {})
        alg.compute_returns(obs)


def test_features_match_the_feedforward_depth_actor(actor_class):
    obs = random_obs()
    actor = build_actor(actor_class, obs)
    # HIMDepthActor's latent is the features; the GRU actor appends its memory to it.
    features = super(actor_class, actor).get_latent(obs)
    assert torch.allclose(actor.get_features(obs), features)
    # Any leading dimensions (padded trajectories during the update).
    stacked = torch.stack([obs, random_obs()])
    assert torch.allclose(actor.get_features(stacked)[0], features, atol=1e-6)
    assert actor.get_latent(obs).shape == (NUM_ENVS, features.shape[-1] + 7)


def test_update_replays_the_rollout(actor_class):
    alg, obs = build_algorithm(actor_class)
    collect_rollout(alg, obs)
    storage = alg.storage
    mini_batch_size = NUM_ENVS // NUM_MINI_BATCHES
    batches = list(storage.recurrent_mini_batch_generator(NUM_MINI_BATCHES, 1))
    assert len(batches) == NUM_MINI_BATCHES
    for i, batch in enumerate(batches):
        envs = slice(i * mini_batch_size, (i + 1) * mini_batch_size)
        # Recurrent recomputation from the stored hidden states gives the rollout's log probabilities.
        with torch.no_grad():
            alg.actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True)
            log_prob = alg.actor.get_output_log_prob(batch.actions)
        assert torch.allclose(log_prob, batch.old_actions_log_prob.squeeze(-1), atol=1e-5)
        # The estimator inputs (unpadded history) line up with the next critic observations of the same envs.
        history = unpad_trajectories(batch.observations["policy"], batch.masks)
        assert torch.equal(history, storage.observations["policy"][:, envs])
        assert torch.equal(batch.next_critic_observations, storage.next_critic_observations[:, envs])


def test_update_trains_gru_and_estimator(actor_class):
    alg, obs = build_algorithm(actor_class)
    collect_rollout(alg, obs)
    gru_before = [p.clone() for p in alg.actor.rnn.parameters()]
    estimator_before = [p.clone() for p in alg.actor.estimator.encoder.parameters()]
    metrics = alg.update()
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert any(not torch.equal(a, b) for a, b in zip(gru_before, alg.actor.rnn.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(estimator_before, alg.actor.estimator.encoder.parameters()))


def rollout_actions(actor, steps):
    actor.reset()
    actions = []
    with torch.no_grad():
        for obs in steps:
            actions.append(actor(obs))
    return actions


def test_jit_export_keeps_the_hidden_state(actor_class):
    obs = random_obs(1)
    actor = build_actor(actor_class, obs)
    steps = [random_obs(1) for _ in range(4)]
    expected = rollout_actions(actor, steps)
    jit_actor = torch.jit.script(actor.as_jit())
    for _ in range(2):  # the second pass checks reset()
        jit_actor.reset()
        for obs, action in zip(steps, expected):
            x = torch.cat([obs["policy"], obs["extra"]], dim=-1)
            assert torch.allclose(jit_actor(x, [obs["depth"]]), action, atol=1e-5)


def test_onnx_export_matches(actor_class, tmp_path):
    obs = random_obs(1)
    actor = build_actor(actor_class, obs)
    steps = [random_obs(1) for _ in range(3)]
    expected = rollout_actions(actor, steps)
    onnx_actor = actor.as_onnx(verbose=False)
    assert onnx_actor.input_names == ["obs", "depth", "h_in"]
    h = torch.zeros(1, 1, 7)
    with torch.no_grad():
        for obs, action in zip(steps, expected):
            out, h = onnx_actor(torch.cat([obs["policy"], obs["extra"]], dim=-1), obs["depth"], h)
            assert torch.allclose(out, action, atol=1e-5)
    torch.onnx.export(
        onnx_actor,
        onnx_actor.get_dummy_inputs(),
        tmp_path / "policy.onnx",
        input_names=onnx_actor.input_names,
        output_names=onnx_actor.output_names,
        opset_version=18,
    )

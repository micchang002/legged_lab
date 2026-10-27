# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks of the HIM actor with a recurrent depth encoder and the installed HIM-PPO (no simulator required)."""

import importlib.util
from pathlib import Path

import pytest
import torch
from rsl_rl.algorithms import HIMPPO
from rsl_rl.models import MLPModel
from rsl_rl.storage import HIMRolloutStorage
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict

NUM_ENVS, NUM_STEPS, NUM_MINI_BATCHES = 6, 10, 2
DEPTH_SHAPE = (1, 12, 16)
GROUPS = {"actor": ["policy", "extra", "depth_updated", "depth"], "critic": ["critic"]}


@pytest.fixture(scope="module")
def actor_class():
    # Import the module alone, without executing the package's Gym registrations.
    path = Path(__file__).parents[1] / "legged_lab_tasks" / "rl" / "him_gru_actor.py"
    spec = importlib.util.spec_from_file_location("_him_gru_actor_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.HIMDepthGRUActor


def random_obs(n=NUM_ENVS, updated=None):
    if updated is None:
        updated = (torch.rand(n, 1) < 0.4).float()
    return TensorDict(
        {
            "policy": torch.randn(n, 12),
            "extra": torch.randn(n, 3),
            "depth_updated": updated,
            "depth": torch.rand(n, *DEPTH_SHAPE),
            "critic": torch.randn(n, 9),
        },
        batch_size=[n],
    )


def build_actor(actor_class, obs):
    torch.manual_seed(3)
    return actor_class(
        obs,
        GROUPS,
        "actor",
        2,
        hidden_dims=[16],
        num_one_step_obs=6,
        estimator_hidden_dims=[16, 4],
        estimator_target_hidden_dims=[8],
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
        cnn_cfg={"output_channels": [4], "kernel_size": [3], "stride": [2], "flatten": True},
        depth_latent_dim=5,
        fusion_hidden_dim=8,
        rnn_hidden_dim=7,
    )


def build_algorithm(actor_class):
    obs = random_obs()
    actor = build_actor(actor_class, obs)
    critic = MLPModel(obs, GROUPS, "critic", 1, hidden_dims=[16])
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
            dones = torch.zeros(NUM_ENVS)
            dones[step % NUM_ENVS] = float(step % 3 == 1)
            updated = (torch.rand(NUM_ENVS, 1) < 0.4).float()
            updated[dones > 0] = 1.0  # a reset always brings a new frame
            obs = random_obs(updated=updated)
            alg.process_env_step(obs, torch.randn(NUM_ENVS), dones, {})
        alg.compute_returns(obs)


def test_policy_input_and_groups(actor_class):
    obs = random_obs()
    actor = build_actor(actor_class, obs)
    # depth_updated is neither an extra policy input nor an estimator input.
    assert actor.obs_groups == ["policy", "extra"]
    assert actor.num_extra == 3
    latent = actor.get_latent(obs)
    feedforward = super(actor_class, actor).get_latent(obs)
    assert latent.shape == feedforward.shape
    # Everything but the depth latent is the feedforward depth actor's input.
    assert torch.equal(latent[:, :-5], feedforward[:, :-5])


def test_gru_steps_only_on_new_frames(actor_class):
    obs = random_obs(updated=torch.ones(NUM_ENVS, 1))
    actor = build_actor(actor_class, obs)
    with torch.no_grad():
        first = actor.get_latent(obs)[:, -5:]
        h = actor.get_hidden_state().clone()
        # No new frame: a different image does not change the hidden state nor the depth latent.
        held = actor.get_latent(random_obs(updated=torch.zeros(NUM_ENVS, 1)))[:, -5:]
        assert torch.equal(actor.get_hidden_state(), h)
        assert torch.equal(held, first)
        # New frames for some envs only.
        mask = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0, 1.0]).unsqueeze(-1)
        actor.get_latent(random_obs(updated=mask))
        changed = (actor.get_hidden_state() != h).any(dim=-1).any(dim=0)
        assert torch.equal(changed, mask.squeeze(-1).bool())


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


def test_update_trains_depth_encoder_and_estimator(actor_class):
    alg, obs = build_algorithm(actor_class)
    collect_rollout(alg, obs)
    modules = {
        "cnn": alg.actor.depth_encoder,
        "fusion": alg.actor.depth_fusion,
        "gru": alg.actor.rnn,
        "output": alg.actor.depth_output,
        "estimator": alg.actor.estimator.encoder,
    }
    before = {name: [p.clone() for p in m.parameters()] for name, m in modules.items()}
    metrics = alg.update()
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    for name, module in modules.items():
        assert any(not torch.equal(a, b) for a, b in zip(before[name], module.parameters())), name


def rollout_actions(actor, steps):
    actor.reset()
    with torch.no_grad():
        return [actor(obs) for obs in steps]


def export_inputs(obs):
    return torch.cat([obs["policy"], obs["extra"]], dim=-1), obs["depth"], obs["depth_updated"]


def test_jit_export_keeps_the_hidden_state(actor_class):
    obs = random_obs(1)
    actor = build_actor(actor_class, obs)
    steps = [random_obs(1, updated=torch.tensor([[u]])) for u in (1.0, 0.0, 1.0, 0.0, 0.0)]
    expected = rollout_actions(actor, steps)
    jit_actor = torch.jit.script(actor.as_jit())
    for _ in range(2):  # the second pass checks reset()
        jit_actor.reset()
        for obs, action in zip(steps, expected):
            assert torch.allclose(jit_actor(*export_inputs(obs)), action, atol=1e-5)


def test_onnx_export_matches(actor_class, tmp_path):
    obs = random_obs(1)
    actor = build_actor(actor_class, obs)
    steps = [random_obs(1, updated=torch.tensor([[u]])) for u in (1.0, 0.0, 1.0)]
    expected = rollout_actions(actor, steps)
    onnx_actor = actor.as_onnx(verbose=False)
    assert onnx_actor.input_names == ["obs", "depth", "depth_updated", "h_in"]
    h = torch.zeros(1, 1, 7)
    with torch.no_grad():
        for obs, action in zip(steps, expected):
            out, h = onnx_actor(*export_inputs(obs), h)
            assert torch.allclose(out, action, atol=1e-5)
    torch.onnx.export(
        onnx_actor,
        onnx_actor.get_dummy_inputs(),
        tmp_path / "policy.onnx",
        input_names=onnx_actor.input_names,
        output_names=onnx_actor.output_names,
        opset_version=18,
    )

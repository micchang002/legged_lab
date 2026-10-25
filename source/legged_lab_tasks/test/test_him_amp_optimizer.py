# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks of AMP optimizer integration with the installed HIM-PPO (no simulator required)."""

import copy
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from rsl_rl.models import HIMActor, MLPModel
from rsl_rl.storage import HIMRolloutStorage
from tensordict import TensorDict


@pytest.fixture
def algorithm_class(monkeypatch):
    # Import the simulator-independent modules without executing the package's Gym registrations.
    root = Path(__file__).parents[1] / "legged_lab_tasks"
    for name in ("_amp_optimizer_test", "_amp_optimizer_test.amp", "_amp_optimizer_test.rl"):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    modules = ("amp.motion", "amp.discriminator", "rl.amp_him_ppo")
    for name, path in ((name, root / f"{name.replace('.', '/')}.py") for name in modules):
        spec = importlib.util.spec_from_file_location(f"_amp_optimizer_test.{name}", path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)

    class TestAMPHIMPPO(module.AMPHIMPPO):
        def load_motion(self, amp_cfg):
            return SimpleNamespace(obs_dim=38, dt=0.02, paths=[], sample=lambda n: torch.randn(n, 76))

    return TestAMPHIMPPO


def build_algorithm(algorithm_class, shared=True, enabled=True, hidden_dims=None):
    torch.manual_seed(7)
    obs = TensorDict({"policy": torch.randn(4, 12), "critic": torch.randn(4, 9)}, batch_size=[4])
    groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = HIMActor(
        obs,
        groups,
        "actor",
        2,
        hidden_dims=[16],
        num_one_step_obs=6,
        estimator_hidden_dims=[16, 4],
        estimator_target_hidden_dims=[8],
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    )
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=[16])
    storage = HIMRolloutStorage("rl", 4, 4, obs, [2], 9, "cpu")
    cfg = dict(
        enabled=enabled,
        coefficient=0.5,
        discriminator_hidden_dims=hidden_dims or [1024, 512],
        shared_optimizer=shared,
        learning_rate=1e-4,
        gradient_penalty=10.0,
        replay_size=64,
        batch_size=8,
    )
    alg = algorithm_class(
        actor,
        critic,
        storage,
        critic_obs_groups=["critic"],
        amp_cfg=cfg,
        num_learning_epochs=2,
        num_mini_batches=2,
        learning_rate=1e-3,
        schedule="adaptive",
        device="cpu",
    )
    return alg, obs


def collect_rollout(alg, obs):
    with torch.no_grad():
        for _ in range(4):
            alg.act(obs)
            obs = TensorDict({"policy": torch.randn(4, 12), "critic": torch.randn(4, 9)}, batch_size=[4])
            alg.process_env_step(obs, torch.ones(4), torch.zeros(4), {"amp_obs": torch.randn(4, 76)})
        alg.compute_returns(obs)


@pytest.mark.parametrize("hidden_dims", [None, [1024, 512, 256]])
def test_shared_adaptive_steps_and_checkpoint(algorithm_class, monkeypatch, hidden_dims):
    alg, obs = build_algorithm(algorithm_class, hidden_dims=hidden_dims)
    assert [layer.out_features for layer in alg.amp.net if isinstance(layer, torch.nn.Linear)] == (
        hidden_dims or [1024, 512]
    ) + [1]
    assert alg.amp.optimizer is alg.optimizer
    assert all(group["lr"] == 1e-3 for group in alg.optimizer.param_groups)
    collect_rollout(alg, obs)
    # Force high KL so the actual HIM-PPO scheduler must lower every parameter group's LR.
    monkeypatch.setattr(alg.actor, "get_kl_divergence", lambda *args: torch.full((4,), 0.1))
    policy_before = [p.detach().clone() for p in alg.actor.parameters()]
    amp_before = [p.detach().clone() for p in alg.amp.net.parameters()]
    metrics = alg.update()
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert any(not torch.equal(a, b) for a, b in zip(policy_before, alg.actor.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(amp_before, alg.amp.net.parameters()))
    assert alg.learning_rate == pytest.approx(1e-3 / 1.5**4)
    assert all(group["lr"] == alg.learning_rate for group in alg.optimizer.param_groups)
    for parameter in alg.amp.net.parameters():
        assert alg.optimizer.state[parameter]["step"].item() == 4
    assert alg.amp.size == 16  # One replay insertion, not one per PPO minibatch.
    assert not alg.optimizer._optimizer_step_pre_hooks

    saved = copy.deepcopy(alg.save())
    assert "optimizer" not in saved["amp_state_dict"]
    restored, obs = build_algorithm(algorithm_class, hidden_dims=hidden_dims)
    restored.load(saved, None, strict=True)
    assert restored.learning_rate == alg.learning_rate
    pairs = torch.randn(4, 76)
    torch.testing.assert_close(restored.amp.reward(pairs), alg.amp.reward(pairs))
    collect_rollout(restored, obs)
    restored.update()
    for parameter in restored.amp.net.parameters():
        assert restored.optimizer.state[parameter]["step"].item() == 8


def test_standalone_go2_keeps_one_fixed_lr_step(algorithm_class):
    alg, obs = build_algorithm(algorithm_class, shared=False)
    collect_rollout(alg, obs)
    alg.update()
    assert alg.amp.optimizer is not alg.optimizer
    assert alg.amp.optimizer.param_groups[0]["lr"] == 1e-4
    for parameter in alg.amp.net.parameters():
        assert alg.amp.optimizer.state[parameter]["step"].item() == 1
    restored, _ = build_algorithm(algorithm_class, shared=False)
    restored.load(copy.deepcopy(alg.save()), None, strict=True)
    assert restored.amp.optimizer.state_dict()["state"]


def test_legacy_checkpoint_loads_models_with_fresh_optimizers(algorithm_class):
    old, obs = build_algorithm(algorithm_class, shared=False)
    collect_rollout(old, obs)
    old.update()
    new, obs = build_algorithm(algorithm_class)
    with pytest.warns(UserWarning, match="fresh PPO/AMP optimizers"):
        new.load(copy.deepcopy(old.save()), None, strict=True)
    assert not new.optimizer.state
    pairs = torch.randn(4, 76)
    torch.testing.assert_close(new.amp.reward(pairs), old.amp.reward(pairs))
    collect_rollout(new, obs)
    new.update()


def test_amp_disabled(algorithm_class):
    alg, obs = build_algorithm(algorithm_class, enabled=False)
    collect_rollout(alg, obs)
    metrics = alg.update()
    assert alg.amp is None
    assert "amp_discriminator" not in metrics


def test_hook_removed_on_failed_update(algorithm_class, monkeypatch):
    alg, obs = build_algorithm(algorithm_class)
    collect_rollout(alg, obs)

    def fail():
        raise RuntimeError("Test failure")

    monkeypatch.setattr(alg.amp, "compute_loss", fail)
    with pytest.raises(RuntimeError, match="Test failure"):
        alg.update()
    assert not alg.optimizer._optimizer_step_pre_hooks

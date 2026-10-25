# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the AMP-PPO algorithm (no Isaac Sim required)."""

from __future__ import annotations

import copy
import tempfile
import torch
from tensordict import TensorDict

from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner

NUM_ENVS = 4
OBS_DIM = 8
NUM_ACTIONS = 4
MAX_EP_LEN = 50
AMP_OBS_DIM = 12


class DummyAmpEnv(VecEnv):
    """Minimal VecEnv that also exposes the AMP environment contract."""

    def __init__(self, device: str = "cpu") -> None:  # noqa: D107
        self.num_envs = NUM_ENVS
        self.num_actions = NUM_ACTIONS
        self.max_episode_length = MAX_EP_LEN
        self.episode_length_buf = torch.zeros(NUM_ENVS, dtype=torch.long, device=device)
        self.device = device
        self.cfg = {}
        # AMP contract
        self.amp_observation_size = AMP_OBS_DIM

    def get_observations(self) -> TensorDict:  # noqa: D102
        data = {"policy": torch.randn(self.num_envs, OBS_DIM, device=self.device)}
        return TensorDict(data, batch_size=[self.num_envs], device=self.device)

    def collect_reference_motions(self, num_samples: int) -> torch.Tensor:  # noqa: D102
        # Expert samples drawn from a shifted distribution so the discriminator has signal to learn.
        return torch.randn(num_samples, AMP_OBS_DIM, device=self.device) + 2.0

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:  # noqa: D102
        self.episode_length_buf += 1
        dones = (self.episode_length_buf >= self.max_episode_length).float()
        self.episode_length_buf[dones.bool()] = 0
        obs = self.get_observations()
        rewards = torch.ones(self.num_envs, device=self.device)  # task reward placeholder, like the AMP env
        extras = {
            "time_outs": torch.zeros(self.num_envs, device=self.device),
            "amp_obs": torch.randn(self.num_envs, AMP_OBS_DIM, device=self.device),
        }
        return obs, rewards, dones, extras


def _make_amp_cfg() -> dict:
    """Return a minimal AMP-PPO training configuration."""
    return {
        "num_steps_per_env": 8,
        "save_interval": 100,
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [32, 32],
            "activation": "elu",
            "distribution_cfg": {"class_name": "GaussianDistribution"},
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": [32, 32],
            "activation": "elu",
        },
        "discriminator": {
            "hidden_dims": [32, 32],
            "activation": "relu",
            "reward_scale": 2.0,
        },
        "algorithm": {
            "class_name": "AMPPPO",
            "num_learning_epochs": 2,
            "num_mini_batches": 2,
            "amp_cfg": {
                "task_reward_coef": 0.0,
                "style_reward_coef": 1.0,
                "discriminator_loss_coef": 5.0,
                "gradient_penalty_coef": 5.0,
                "logit_reg_coef": 0.05,
                "weight_decay_coef": 1.0e-4,
                "replay_buffer_size": 10_000,
                "amp_batch_size": 64,
            },
        },
    }


def _build_runner(log_dir: str | None = None) -> OnPolicyRunner:
    return OnPolicyRunner(DummyAmpEnv(), _make_amp_cfg(), log_dir=log_dir, device="cpu")


class TestAmpConstruction:
    def test_runner_creates_amp_algorithm(self) -> None:
        runner = _build_runner()
        assert runner.alg.actor is not None
        assert runner.alg.critic is not None
        assert runner.alg.discriminator is not None
        assert runner.alg.collect_reference_motions is not None


class TestAmpLearnLoop:
    def test_learn_runs_without_error(self) -> None:
        runner = _build_runner()
        runner.learn(num_learning_iterations=2)

    def test_learn_updates_actor(self) -> None:
        runner = _build_runner()
        before = {n: p.clone() for n, p in runner.alg.actor.named_parameters()}
        runner.learn(num_learning_iterations=2)
        changed = any(not torch.equal(before[n], p) for n, p in runner.alg.actor.named_parameters())
        assert changed, "Actor parameters should change after learning"

    def test_learn_updates_discriminator(self) -> None:
        runner = _build_runner()
        before = {n: p.clone() for n, p in runner.alg.discriminator.named_parameters()}
        runner.learn(num_learning_iterations=2)
        changed = any(not torch.equal(before[n], p) for n, p in runner.alg.discriminator.named_parameters())
        assert changed, "Discriminator parameters should change after learning"

    def test_discriminator_learns_to_separate(self) -> None:
        """After training, the discriminator should score expert samples above agent samples."""
        torch.manual_seed(0)
        runner = _build_runner()
        runner.learn(num_learning_iterations=10)
        disc = runner.alg.discriminator
        disc.eval()
        with torch.no_grad():
            expert = runner.env.collect_reference_motions(256)
            agent = torch.randn(256, AMP_OBS_DIM)
            assert disc(expert).mean().item() > disc(agent).mean().item()


class TestAmpSaveLoad:
    def test_save_load_restores_discriminator(self) -> None:
        runner = _build_runner()
        runner.learn(num_learning_iterations=2)
        with tempfile.NamedTemporaryFile(suffix=".pt") as f:
            runner.save(f.name)
            saved_disc = copy.deepcopy(runner.alg.discriminator.state_dict())
            runner.learn(num_learning_iterations=2)
            runner.load(f.name)
            for key, param in runner.alg.discriminator.state_dict().items():
                assert torch.equal(saved_disc[key], param), f"Discriminator param '{key}' not restored after load"

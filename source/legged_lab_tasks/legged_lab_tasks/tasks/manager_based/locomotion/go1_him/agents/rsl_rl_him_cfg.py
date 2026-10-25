# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL runner configuration for the Go1 Hybrid Internal Model (HIM) task.

This uses the modern (rsl-rl >= 5.0) ``actor``/``critic`` model configuration. The actor is backed by
``rsl_rl.models:HIMActor`` (MLP head + embedded HIM estimator) and the algorithm by ``rsl_rl.algorithms:HIMPPO``,
both resolved by class name at runtime.
"""

from __future__ import annotations

from dataclasses import MISSING

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class HIMActorModelCfg(RslRlMLPModelCfg):
    """Actor model backed by ``rsl_rl.models:HIMActor`` (MLP head + HIM estimator)."""

    class_name: str = "rsl_rl.models:HIMActor"

    num_one_step_obs: int = 45
    """Dimension of a single one-step observation (the actor observation is a stacked history of these)."""

    num_vel: int = 3
    """Dimension of the explicit base-velocity estimate produced by the estimator."""

    estimator_hidden_dims: list[int] = MISSING
    """Encoder hidden dimensions of the estimator. The last entry is the latent dimension."""

    estimator_target_hidden_dims: list[int] = MISSING
    """Hidden dimensions of the estimator's target/projection network."""

    estimator_learning_rate: float = 1.0e-3
    """Learning rate for the estimator's own optimizer."""

    estimator_max_grad_norm: float = 10.0
    """Gradient-norm clipping for the estimator update."""

    estimator_bt_lambda: float = 5.0e-3
    """Weight of the Barlow-Twins off-diagonal (redundancy) term."""


@configclass
class Go1HIMRoughRunnerCfg(RslRlOnPolicyRunnerCfg):
    """On-policy runner configuration for the Go1 HIM rough-terrain task."""

    num_steps_per_env = 24
    max_iterations = 5000
    save_interval = 100
    experiment_name = "go1_him_rough"

    # Use the modern actor/critic model configs instead of the deprecated `policy` config.
    policy = MISSING
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}

    actor = HIMActorModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
        num_one_step_obs=45,
        num_vel=3,
        estimator_hidden_dims=[256, 128, 16],
        estimator_target_hidden_dims=[128, 64],
        estimator_learning_rate=1.0e-3,
        estimator_max_grad_norm=10.0,
        estimator_bt_lambda=5.0e-3,
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=None,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="rsl_rl.algorithms:HIMPPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class Go1HIMRoughRunnerCfg_PLAY(Go1HIMRoughRunnerCfg):
    """Play runner configuration (fewer iterations)."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 10

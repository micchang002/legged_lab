# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL runner configuration for the A1 parkour task.

The actor is ``rsl_rl.models:HIMDepthActor`` (MLP head + embedded HIM estimator + depth CNN encoder) and the algorithm
:class:`~legged_lab_tasks.rl.AMPHIMPPO` (HIM-PPO + AMP), with WMP's A1 mocap reference clips. The GRU variant
(:class:`A1ParkourGRURunnerCfg`) replaces the actor's depth embedding by Extreme Parkour's recurrent depth encoder.
"""

from __future__ import annotations

from dataclasses import MISSING, fields

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlCNNModelCfg, RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg

from legged_lab_tasks.data import DATA_DIR
from legged_lab_tasks.rl import AMPHIMPPOCfg, HIMDepthActorModelCfg, HIMDepthGRUActorModelCfg, WMPAMPCfg

from ..rough_env_cfg import NUM_ONE_STEP_OBS

A1_MOTION_DIR = str(DATA_DIR / "motions" / "a1_wmp")
"""WMP's A1 clips (hop1, hop2, trot1, trot2), stored in FL, FR, RL, RR leg order."""


@configclass
class A1ParkourRunnerCfg(RslRlOnPolicyRunnerCfg):
    """On-policy runner configuration for the A1 parkour task."""

    num_steps_per_env = 24
    max_iterations = 15000
    save_interval = 1000
    experiment_name = "a1_him_rough"
    # clip_actions = 6.0
    # Actions are not clipped (WMP a1_amp clips the raw actions at +-6, joint targets within default +- 1.5 rad), so the
    # exported policy needs no clipping at deployment either.

    # Use the modern actor/critic model configs instead of the deprecated `policy` config.
    policy = MISSING
    # The first actor group is the proprioceptive history (HIM estimator input); "depth" goes through the CNN.
    obs_groups = {"actor": ["policy", "depth"], "critic": ["critic"]}

    actor = HIMDepthActorModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
        num_one_step_obs=NUM_ONE_STEP_OBS,
        num_vel=3,
        estimator_hidden_dims=[256, 128, 16],
        estimator_target_hidden_dims=[128, 64],
        estimator_learning_rate=1.0e-3,
        estimator_max_grad_norm=10.0,
        estimator_bt_lambda=5.0e-3,
        # lightweight three-layer CNN embedding of the (2, 48, 64) depth stack (RENet)
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(
            output_channels=[16, 32, 32],
            kernel_size=[5, 3, 3],
            stride=[2, 2, 2],
            activation="elu",
            flatten=True,
        ),
        depth_latent_dim=32,
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=None,
    )
    algorithm = AMPHIMPPOCfg(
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
        # WMP a1_amp: discriminator trained on every PPO minibatch with PPO's optimizer and adaptive LR, on a
        # minibatch-sized batch (4096 envs x 24 steps / 4 minibatches) from a 1M-transition replay buffer.
        amp_cfg=WMPAMPCfg(
            motion_dir=A1_MOTION_DIR,
            coefficient=1.0,
            discriminator_hidden_dims=[1024, 512],
            shared_optimizer=True,
            learning_rate=1.0e-4,  # unused with the shared optimizer
            gradient_penalty=10.0,
            replay_size=1000000,
            batch_size=24576,
        ),
    )


@configclass
class A1ParkourRunnerCfg_PLAY(A1ParkourRunnerCfg):
    """Play runner configuration (fewer iterations)."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 10


@configclass
class A1ParkourGRURunnerCfg(A1ParkourRunnerCfg):
    """:class:`A1ParkourRunnerCfg` with Extreme Parkour's recurrent depth encoder in the actor
    (:class:`~legged_lab_tasks.rl.HIMDepthGRUActor`).

    The depth CNN embedding (32) is merged with the one-step observation by an MLP (128 -> 32) and fed to a 512-unit
    GRU that steps on new depth frames, followed by a linear + tanh layer to the 32-d depth latent, Extreme Parkour's
    sizes. The estimator, the CNN layers, the policy MLP, the critic and PPO + AMP are the baseline's. The runs are
    logged under their own experiment name.
    """

    experiment_name = "a1_him_gru_rough"
    obs_groups = {"actor": ["policy", "depth_updated", "depth"], "critic": ["critic"]}

    def __post_init__(self):
        super().__post_init__()
        baseline_actor = {f.name: getattr(self.actor, f.name) for f in fields(self.actor) if f.name != "class_name"}
        self.actor = HIMDepthGRUActorModelCfg(
            **baseline_actor, fusion_hidden_dim=128, rnn_hidden_dim=512, rnn_num_layers=1
        )


@configclass
class A1ParkourGRURunnerCfg_PLAY(A1ParkourGRURunnerCfg):
    """Play runner configuration of the GRU variant (fewer iterations)."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 10

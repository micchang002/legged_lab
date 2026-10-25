# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL runner configuration for the Unitree H2 Hybrid Internal Model (HIM) task.

Same HIM pipeline as the Go2 HIM task (``rsl_rl.models:HIMDepthActor`` + ``rsl_rl.algorithms:HIMPPO``), resized
for the H2's one-step observation over its 18 actioned joints (``num_one_step_obs = 3 + 3 + 3 + 18 + 18 + 18 = 63``).
The flat quick-test runner drops depth and uses the plain ``rsl_rl.models:HIMActor`` with the same head/estimator.
The algorithm is the local ``H2AMPHIMPPO`` (the Go2 HIM ``AMPHIMPPO`` with H2 CSV reference clips), resolved by class
name.
"""

from __future__ import annotations

from dataclasses import MISSING

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlCNNModelCfg, RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from ..amp import AMP_MOTION_FILES, AMP_MOTION_JOINTS, DEFAULT_MOTION_FPS, H1_TERRAIN_MOTION_CLASSES

# One-step (proprioceptive) observation dimension for the H2 (must match `NUM_ONE_STEP_OBS` in rough_env_cfg.py).
# = 3 + 3 + 3 + 18 + 18 + 18 (proprioception over the 18 actioned joints) = 63.
# Depth images are encoded separately; height scans are critic-only.
NUM_ONE_STEP_OBS = 9 + 3 * len(AMP_MOTION_JOINTS)


@configclass
class H2AMPCfg:
    """Motion-class-conditioned AMP; shares PPO's optimizer and adaptive LR; the additive reward is scaled by control
    dt."""

    enabled: bool = True
    motion_files: dict[str, list[str]] = AMP_MOTION_FILES
    """soma-retargeter CSV clips per motion class (equally weighted within a class). The classes must be the env's
    ``amp_motion_classes``."""
    motion_fps: float = DEFAULT_MOTION_FPS
    """Frame rate of the CSV clips (that of the source BVH; the CSV does not store it)."""
    coefficient: float = 2.0
    discriminator_hidden_dims: list[int] = [1024, 512, 256]
    shared_optimizer: bool = True
    """Train the discriminator on each PPO minibatch using PPO's learning_rate and schedule."""
    learning_rate: float = 1.0e-4
    """Used only if shared_optimizer is False."""
    gradient_penalty: float = 10.0
    replay_size: int = 100000
    batch_size: int = 1024
    step_dt: float = 0.02  # overwritten from the environment when the algorithm is constructed
    joint_names: list[str] = AMP_MOTION_JOINTS  # overwritten from the environment when the algorithm is constructed
    class_names: list[str] = list(AMP_MOTION_FILES)  # overwritten from the environment when the algorithm is constructed


@configclass
class H2AMPHIMPPOCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "legged_lab_tasks.tasks.manager_based.locomotion.h2_him.agents.amp_him_ppo:H2AMPHIMPPO"
    amp_cfg: H2AMPCfg = H2AMPCfg()


@configclass
class HIMActorModelCfg(RslRlMLPModelCfg):
    """Actor model backed by ``rsl_rl.models:HIMActor`` (MLP head + HIM estimator)."""

    class_name: str = "rsl_rl.models:HIMActor"

    num_one_step_obs: int = NUM_ONE_STEP_OBS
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
class HIMDepthActorModelCfg(HIMActorModelCfg):
    """Actor model backed by ``rsl_rl.models:HIMDepthActor`` (HIM actor + CNN encoder for 2D depth groups)."""

    class_name: str = "rsl_rl.models:HIMDepthActor"

    cnn_cfg: RslRlCNNModelCfg.CNNCfg = MISSING
    """CNN encoder configuration, shared by all 2D (depth) actor observation groups."""

    depth_latent_dim: int = 32
    """Dimension of the depth embedding (linear projection of the flattened CNN output)."""


def him_actor_kwargs(num_one_step_obs: int = NUM_ONE_STEP_OBS) -> dict:
    """MLP head + HIM estimator settings shared by the H2 actors (rough with depth, flat, tracking); the estimator
    optimizer settings are the :class:`HIMActorModelCfg` defaults."""
    return dict(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
        num_one_step_obs=num_one_step_obs,
        estimator_hidden_dims=[256, 128, 16],
        estimator_target_hidden_dims=[128, 64],
    )


@configclass
class H2HIMRoughRunnerCfg(RslRlOnPolicyRunnerCfg):
    """On-policy runner configuration for the H2 HIM rough-terrain task."""

    num_steps_per_env = 24
    max_iterations = 5000
    save_interval = 500
    experiment_name = "h2_him_rough"

    # Use the modern actor/critic model configs instead of the deprecated `policy` config.
    policy = MISSING
    # Actor: "policy" is the proprio history (-> HIM estimator); "depth" is the D435 frame stack, embedded by the CNN.
    # Height scans are privileged critic inputs only.
    # Order matters: the history group must be first.
    obs_groups = {"actor": ["policy", "depth"], "critic": ["critic"]}

    actor = HIMDepthActorModelCfg(
        **him_actor_kwargs(),
        # lightweight three-layer CNN embedding of the (2, 48, 64) depth stack, as in Go2 HIM (RENet)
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
    algorithm = H2AMPHIMPPOCfg(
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
class H2HIMRoughRunnerCfg_PLAY(H2HIMRoughRunnerCfg):
    """Play runner configuration (fewer iterations)."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 10


@configclass
class H2HIMRoughH1TerrainRunnerCfg(H2HIMRoughRunnerCfg):
    """Runner configuration for the H2 HIM task on the H1 rough terrain (separate log folder).

    AMP loads only the clips of the env's two classes (``walk_forward``, ``stair_up``), so the one-hot is 2 wide.
    """

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "h2_him_rough_h1_terrain"
        self.algorithm.amp_cfg.motion_files = {name: AMP_MOTION_FILES[name] for name in H1_TERRAIN_MOTION_CLASSES}
        self.algorithm.amp_cfg.class_names = list(H1_TERRAIN_MOTION_CLASSES)


@configclass
class H2HIMRoughH1TerrainRunnerCfg_PLAY(H2HIMRoughH1TerrainRunnerCfg):
    """Play runner configuration (fewer iterations)."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 10


@configclass
class H2HIMFlatRunnerCfg(H2HIMRoughRunnerCfg):
    """Runner configuration for the flat-ground quick-test task: plain ``HIMActor``, no depth input."""

    obs_groups = {"actor": ["policy"], "critic": ["critic"]}

    actor = HIMActorModelCfg(**him_actor_kwargs())

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 1500
        self.experiment_name = "h2_him_flat"


@configclass
class H2HIMFlatRunnerCfg_PLAY(H2HIMFlatRunnerCfg):
    """Play runner configuration (fewer iterations)."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 10

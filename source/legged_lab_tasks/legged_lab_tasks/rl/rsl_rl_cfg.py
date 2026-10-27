# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL configurations of the HIM actors and the AMP algorithms, shared by the tasks.

They use the modern (rsl-rl >= 5.0) ``actor``/``critic`` model configuration. The HIM actors are
``rsl_rl.models:HIMActor`` (MLP head + embedded HIM estimator), ``rsl_rl.models:HIMDepthActor`` (plus a depth CNN
encoder) and :class:`legged_lab_tasks.rl.HIMDepthGRUActor` (with a recurrent depth encoder instead); the AMP algorithms are the local extensions of ``rsl_rl.algorithms:HIMPPO`` in
:mod:`legged_lab_tasks.rl.amp_him_ppo`. All are resolved by class name at runtime.

The AMP hyperparameters and reference clips are task settings, so they have no defaults here: every task sets them in
its runner configuration.
"""

from __future__ import annotations

from dataclasses import MISSING

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlCNNModelCfg, RslRlMLPModelCfg, RslRlPpoAlgorithmCfg

##
# HIM actors
##


@configclass
class HIMActorModelCfg(RslRlMLPModelCfg):
    """Actor model backed by ``rsl_rl.models:HIMActor`` (MLP head + HIM estimator)."""

    class_name: str = "rsl_rl.models:HIMActor"

    num_one_step_obs: int = MISSING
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


@configclass
class HIMDepthGRUActorModelCfg(HIMDepthActorModelCfg):
    """Actor model backed by :class:`~legged_lab_tasks.rl.HIMDepthGRUActor` (HIM actor + Extreme Parkour's recurrent
    depth encoder)."""

    class_name: str = "legged_lab_tasks.rl.him_gru_actor:HIMDepthGRUActor"

    depth_updated_group: str = "depth_updated"
    """Actor observation group that is 1 at the steps with a new depth frame (the GRU steps only then)."""

    fusion_hidden_dim: int = 128
    """Hidden layer size of the MLP merging the depth embedding with the one-step observation."""

    rnn_hidden_dim: int = 512
    """Dimension of the GRU hidden state."""

    rnn_num_layers: int = 1
    """Number of GRU layers."""


##
# AMP algorithms
##


@configclass
class AMPCfg:
    """Settings of the AMP style reward and its discriminator, common to both AMP algorithms.

    The hyperparameters have no defaults: they depend on the task (robot, clips, other rewards), so every task sets
    them in its runner configuration. The fields at the end are filled in from the environment when the algorithm is
    constructed and are not set by the tasks.
    """

    enabled: bool = True
    """Add the AMP style reward; if False, the algorithm is plain HIM-PPO."""

    coefficient: float = MISSING
    """Scale of the style reward: ``coefficient * step_dt * max(0, 1 - 0.25 (d - 1)^2)`` per step for a discriminator
    score ``d``, added to the task reward."""

    discriminator_hidden_dims: list[int] = MISSING
    """Hidden layer sizes of the discriminator MLP."""

    shared_optimizer: bool = MISSING
    """Train the discriminator on each PPO minibatch with PPO's optimizer, learning rate and schedule. If False, it is
    trained once per rollout with its own Adam optimizer at :attr:`learning_rate`."""

    learning_rate: float = MISSING
    """Learning rate of the discriminator's own optimizer (used only if :attr:`shared_optimizer` is False)."""

    gradient_penalty: float = MISSING
    """Weight of the gradient penalty on expert transitions."""

    replay_size: int = MISSING
    """Number of policy transitions kept in the discriminator's replay buffer."""

    batch_size: int = MISSING
    """Number of expert and of policy transitions per discriminator update."""

    # -- filled in from the environment when the algorithm is constructed
    step_dt: float | None = None
    """Control interval of the environment."""

    joint_names: list[str] | None = None
    """The environment's ``amp_motion_joints``; the clips must use this joint order."""


@configclass
class WMPAMPCfg(AMPCfg):
    """AMP of :class:`AMPHIMPPOCfg`: WM_loco ``.txt`` clips (:class:`~legged_lab_tasks.amp.MotionLibrary`) and the
    :class:`~legged_lab_tasks.amp.WMPAMP` discriminator."""

    motion_dir: str = MISSING
    """Folder of the ``.txt`` reference clips."""


@configclass
class AMPHIMPPOCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "legged_lab_tasks.rl.amp_him_ppo:AMPHIMPPO"
    amp_cfg: WMPAMPCfg = MISSING


@configclass
class ConditionalAMPCfg(AMPCfg):
    """AMP of :class:`ConditionalAMPHIMPPOCfg`: soma-retargeter CSV clips per motion class
    (:class:`~legged_lab_tasks.amp.CSVMotionLibrary`) and the class-conditioned
    :class:`~legged_lab_tasks.amp.ConditionalAMP` discriminator."""

    motion_files: dict[str, list[str]] = MISSING
    """CSV clips per motion class (equally weighted within a class). The classes must be the env's
    ``amp_motion_classes``."""

    motion_fps: float = MISSING
    """Frame rate of the CSV clips (that of the source BVH; the CSV does not store it)."""

    # -- filled in from the environment when the algorithm is constructed
    class_names: list[str] | None = None
    """The environment's ``amp_motion_classes``, in one-hot order."""


@configclass
class ConditionalAMPHIMPPOCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "legged_lab_tasks.rl.amp_him_ppo:ConditionalAMPHIMPPO"
    amp_cfg: ConditionalAMPCfg = MISSING

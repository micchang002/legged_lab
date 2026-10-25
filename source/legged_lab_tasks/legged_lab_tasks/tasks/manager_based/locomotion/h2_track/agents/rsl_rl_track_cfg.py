# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL runner configuration of the H2 tracking task: the H2 HIM actor (no depth) with ``H2AMPHIMPPO``.

The actor's first group is the proprioceptive history (``num_one_step_obs = 69``) routed through the HIM estimator; the
``motion`` group (reference command) goes straight to the policy MLP. AMP uses the single tracked clip and acts as a
style regularizer next to the tracking rewards.
"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg

from ...h2_him.agents.rsl_rl_him_cfg import H2AMPCfg, H2AMPHIMPPOCfg, HIMActorModelCfg
from ..amp import TRACK_ACTION_JOINTS, TRACK_MOTION_FILES, clip_files
from ..track_env_cfg import NUM_ONE_STEP_OBS


@configclass
class H2TrackFlatRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 500
    experiment_name = "h2_track_flash_step"

    obs_groups = {"actor": ["policy", "motion"], "critic": ["critic"]}

    actor = HIMActorModelCfg(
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
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        amp_cfg=H2AMPCfg(
            motion_files=TRACK_MOTION_FILES,
            coefficient=1.0,
            joint_names=TRACK_ACTION_JOINTS,
            class_names=list(TRACK_MOTION_FILES),
        ),
    )


@configclass
class H2TrackFlatRunnerCfg_PLAY(H2TrackFlatRunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 10


def use_clip(cfg: H2TrackFlatRunnerCfg, name: str):
    """AMP on the clip ``name`` (one class, as the environment labels it), logged under its own experiment."""
    cfg.algorithm.amp_cfg.motion_files = clip_files(name)[1]
    cfg.algorithm.amp_cfg.class_names = [name]
    cfg.experiment_name = f"h2_track_{name}"


@configclass
class H2TrackFlashStepDanceRunnerCfg(H2TrackFlatRunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        use_clip(self, "flash_step_dance")


@configclass
class H2TrackFlashStepDanceRunnerCfg_PLAY(H2TrackFlatRunnerCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        use_clip(self, "flash_step_dance")

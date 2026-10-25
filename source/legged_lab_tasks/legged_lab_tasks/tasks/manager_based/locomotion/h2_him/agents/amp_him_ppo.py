# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""HIM-PPO with H2 CSV reference clips and motion-class-conditioned additive AMP, sharing PPO's optimizer by default."""

from ...go2_him.agents.amp_him_ppo import AMPHIMPPO
from ..amp import ConditionalAMP, CSVMotionLibrary


class H2AMPHIMPPO(AMPHIMPPO):
    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        # One-hot order of the motion classes, as the environment labels its robots.
        cfg["algorithm"]["amp_cfg"]["class_names"] = env.unwrapped.amp_motion_classes
        return AMPHIMPPO.construct_algorithm(obs, env, cfg, device)

    def load_motion(self, amp_cfg):
        return CSVMotionLibrary(
            amp_cfg["motion_files"],
            self.device,
            fps=amp_cfg["motion_fps"],
            dt=amp_cfg["step_dt"],
            joint_names=amp_cfg["joint_names"],
            class_names=amp_cfg["class_names"],
        )

    def build_amp(self, motion, amp_cfg, optimizer):
        return ConditionalAMP(motion, amp_cfg, self.device, optimizer=optimizer)

    def amp_inputs(self, extras):
        return extras["amp_obs"].to(self.device), extras["amp_class"].to(self.device)

    def update(self):
        metrics = super().update()
        if self.amp is not None:
            metrics.update(self.amp.pop_class_rewards())
        return metrics


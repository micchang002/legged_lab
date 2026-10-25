# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""HIM-PPO with additive AMP and standalone or shared discriminator optimization.

- :class:`AMPHIMPPO`: WM_loco ``.txt`` clips (:class:`~legged_lab_tasks.amp.MotionLibrary`) and the
  :class:`~legged_lab_tasks.amp.WMPAMP` discriminator; the environment is a :class:`~legged_lab_tasks.amp.AMPEnv`.
- :class:`ConditionalAMPHIMPPO`: soma-retargeter CSV clips grouped by motion class
  (:class:`~legged_lab_tasks.amp.CSVMotionLibrary`) and the class-conditioned
  :class:`~legged_lab_tasks.amp.ConditionalAMP`; the environment is a :class:`~legged_lab_tasks.amp.ConditionalAMPEnv`.

Both are resolved by class name from the runner configuration (:mod:`legged_lab_tasks.rl.rsl_rl_cfg`).
"""

import warnings

import torch
from rsl_rl.algorithms.him_ppo import HIMPPO

from ..amp.discriminator import WMPAMP, ConditionalAMP
from ..amp.motion import CSVMotionLibrary, MotionLibrary


class AMPHIMPPO(HIMPPO):
    """Add AMP to HIM-PPO, either separately per rollout or with each PPO optimizer step."""

    def __init__(self, *args, amp_cfg, **kwargs):
        super().__init__(*args, **kwargs)
        self.amp = None
        self._amp_pairs = []
        self._amp_reward_sum = 0.0
        if amp_cfg["enabled"]:
            if self.is_multi_gpu:
                raise NotImplementedError("AMP currently supports single-process training only")
            motion = self.load_motion(amp_cfg)
            self.amp = self.build_amp(
                motion, amp_cfg, optimizer=self.optimizer if amp_cfg["shared_optimizer"] else None
            )
            print(f"[AMP] Loaded {len(motion.paths)} reference clips: {[str(p) for p in motion.paths]}")

    def load_motion(self, amp_cfg):
        """Reference motion library; override to read other clip formats (must expose ``obs_dim``, ``dt``, ``paths``
        and ``sample``)."""
        return MotionLibrary(
            amp_cfg["motion_dir"], self.device, joint_names=amp_cfg["joint_names"], dt=amp_cfg["step_dt"]
        )

    def build_amp(self, motion, amp_cfg, optimizer):
        """Discriminator; override to use a :class:`WMPAMP` subclass."""
        return WMPAMP(motion, amp_cfg, self.device, optimizer=optimizer)

    def amp_inputs(self, extras):
        """Discriminator inputs of one env step, passed to ``amp.reward`` / ``amp.update`` / ``amp.store_transitions``."""
        return (extras["amp_obs"].to(self.device),)

    def _cat_amp_inputs(self):
        return tuple(torch.cat(parts, 0) for parts in zip(*self._amp_pairs))

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        # Follow the actual control interval if dt or decimation was overridden.
        cfg["algorithm"]["amp_cfg"]["step_dt"] = env.unwrapped.step_dt
        # Validate clip JointNames against the order the environment reads AMP states in.
        cfg["algorithm"]["amp_cfg"]["joint_names"] = env.unwrapped.amp_motion_joints
        return HIMPPO.construct_algorithm(obs, env, cfg, device)

    def process_env_step(self, obs, rewards, dones, extras):
        if self.amp is not None:
            inputs = self.amp_inputs(extras)
            style = self.amp.reward(*inputs)
            # Runner logging sees the same augmented rewards as PPO. The environment's
            # Episode_Reward/* logs remain the individual task reward terms.
            rewards.add_(style)
            self._amp_pairs.append(tuple(x.detach().clone() for x in inputs))
            self._amp_reward_sum += style.mean().item()
        super().process_env_step(obs, rewards, dones, extras)

    def update(self):
        if self.amp is not None and self.amp.shared_optimizer and self._amp_pairs:
            return self._update_shared_amp()
        metrics = super().update()  # includes the HIM estimator's independent optimizer
        if self.amp is not None and self._amp_pairs:
            metrics.update(self.amp.update(*self._cat_amp_inputs()))
            metrics["amp_reward"] = self._amp_reward_sum / len(self._amp_pairs)
            self._amp_pairs.clear()
            self._amp_reward_sum = 0.0
        return metrics

    def _update_shared_amp(self):
        self.amp.store_transitions(*self._cat_amp_inputs())
        totals = {}
        num_updates = 0

        def backward_amp(optimizer, args, kwargs):
            # HIM-PPO has already zeroed gradients, backpropagated/clipped its loss, and adapted all group LRs.
            # AMP parameters are disjoint from actor/critic parameters, so this is equivalent to adding the
            # discriminator loss to PPO's loss, with a single shared optimizer step for both networks.
            nonlocal num_updates
            loss, amp_metrics = self.amp.compute_loss()
            loss.backward()
            for key, value in amp_metrics.items():
                totals[key] = totals.get(key, 0.0) + value
            num_updates += 1

        # Scope the hook to PPO.update(): the HIM estimator retains its own optimizer.
        handle = self.optimizer.register_step_pre_hook(backward_amp)
        try:
            metrics = super().update()
        finally:
            handle.remove()
        metrics.update({key: value / num_updates for key, value in totals.items()})
        metrics["amp_reward"] = self._amp_reward_sum / len(self._amp_pairs)
        self._amp_pairs.clear()
        self._amp_reward_sum = 0.0
        return metrics

    def save(self):
        state = super().save()
        if self.amp is not None:
            state["amp_state_dict"] = self.amp.state_dict()
        return state

    def load(self, loaded_dict, load_cfg, strict):
        load_optimizer = load_cfg is None or load_cfg.get("optimizer", False)
        if self.amp is not None and self.amp.shared_optimizer and load_optimizer:
            saved_groups = loaded_dict["optimizer_state_dict"]["param_groups"]
            if len(saved_groups) != len(self.optimizer.param_groups):
                # Older checkpoints used separate PPO/AMP optimizers. Load their models, but start fresh
                # optimizer moments rather than passing an incompatible parameter layout to Adam.
                warnings.warn("Checkpoint optimizer layout differs; loading models with fresh PPO/AMP optimizers.")
                load_cfg = (
                    dict(load_cfg)
                    if load_cfg is not None
                    else {"actor": True, "critic": True, "iteration": True, "rnd": True}
                )
                load_cfg["optimizer"] = False
                load_optimizer = False
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        if self.amp is not None and self.amp.shared_optimizer and load_optimizer:
            self.learning_rate = self.optimizer.param_groups[0]["lr"]
        if self.amp is not None:
            if "amp_state_dict" in loaded_dict:
                self.amp.load_state_dict(
                    loaded_dict["amp_state_dict"],
                    load_optimizer=load_cfg is None or load_cfg.get("optimizer", False),
                    strict=strict,
                )
            else:
                warnings.warn("Checkpoint has no AMP state; starting with a fresh discriminator and normalizer.")
        self._amp_pairs.clear()
        self._amp_reward_sum = 0.0
        return load_iteration


class ConditionalAMPHIMPPO(AMPHIMPPO):
    """:class:`AMPHIMPPO` with CSV reference clips and a motion-class-conditioned discriminator."""

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        # One-hot order of the motion classes, as the environment labels its robots.
        cfg["algorithm"]["amp_cfg"]["class_names"] = env.unwrapped.amp_motion_classes
        return AMPHIMPPO.construct_algorithm(obs, env, cfg, device)

    def load_motion(self, amp_cfg):
        return CSVMotionLibrary(
            amp_cfg["motion_files"],
            self.device,
            joint_names=amp_cfg["joint_names"],
            fps=amp_cfg["motion_fps"],
            dt=amp_cfg["step_dt"],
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

# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Hybrid Internal Model (HIM) PPO algorithm.

:class:`HIMPPO` extends the standard :class:`~rsl_rl.algorithms.PPO`. In addition to the usual actor/critic PPO update,
it trains a :class:`~rsl_rl.modules.HIMEstimator` (embedded inside the :class:`~rsl_rl.models.HIMActor`) with a
self-supervised objective. The estimator owns its own optimizer and is updated once per mini-batch using the
observation history (encoder input) and the *next* critic observation (which supplies the ground-truth base velocity
and the next one-step observation used as the target view).

Because the estimator outputs are detached inside the actor forward pass, the PPO loss produces no gradient for the
estimator parameters, so the two optimizers do not interfere.

Reference:
    - Long et al. "Hybrid Internal Model: Learning Agile Legged Locomotion with Simulated Robot Training." (2024).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.env import VecEnv
from rsl_rl.models import HIMActor, MLPModel
from rsl_rl.storage import HIMRolloutStorage
from rsl_rl.utils import resolve_callable, resolve_obs_groups, unpad_trajectories


class HIMPPO(PPO):
    """PPO with an auxiliary self-supervised HIM estimator."""

    actor: HIMActor
    """The HIM actor (MLP head + embedded estimator)."""

    def __init__(self, actor: HIMActor, critic: MLPModel, storage: HIMRolloutStorage, critic_obs_groups: list[str], **kwargs) -> None:
        """Initialize HIM-PPO.

        Args:
            actor: The HIM actor model.
            critic: The critic model.
            storage: The HIM rollout storage.
            critic_obs_groups: Observation groups that form the critic observation. Used to assemble the next critic
                observation for the estimator update.
            **kwargs: Forwarded to :class:`~rsl_rl.algorithms.PPO`.
        """
        super().__init__(actor, critic, storage, **kwargs)
        self.critic_obs_groups = critic_obs_groups
        # Use the HIM transition so that the next critic observation is recorded.
        self.transition = HIMRolloutStorage.Transition()

    def _critic_obs(self, obs: TensorDict) -> torch.Tensor:
        """Assemble the critic observation tensor from the configured observation groups."""
        return torch.cat([obs[group] for group in self.critic_obs_groups], dim=-1)

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> None:
        """Record the next critic observation, then run the standard PPO bookkeeping."""
        # ``obs`` is the observation *after* the environment step, i.e. the next observation.
        self.transition.next_critic_observations = self._critic_obs(obs).detach().clone()
        super().process_env_step(obs, rewards, dones, extras)

    def update(self) -> dict[str, float]:
        """Run PPO optimization epochs plus the per-mini-batch estimator update."""
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_estimation_loss = 0.0
        mean_bt_loss = 0.0

        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for batch in generator:
            # Recompute actions log prob, entropy and values for the current batch.
            self.actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)  # type: ignore
            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
            distribution_params = self.actor.output_distribution_params
            entropy = self.actor.output_entropy

            # Adaptive learning-rate schedule based on KL divergence.
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore
                    kl_mean = torch.mean(kl)

                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # --- Estimator update (separate optimizer, isolated from PPO loss) ---
            # The estimator consumes only the proprioceptive history (the first actor group). Any additional actor
            # groups (e.g. a height scan) are fed straight to the policy MLP and bypass the estimator. With a single
            # actor group this is identical to using that one group.
            obs_history = batch.observations[self.actor.obs_groups[0]]
            next_critic_obs = batch.next_critic_observations
            if batch.masks is not None:
                # Recurrent batches hold zero-padded trajectories: train on the valid steps, aligned with the
                # (time, env) layout of the next critic observations.
                obs_history = unpad_trajectories(obs_history, batch.masks).flatten(0, 1)
                next_critic_obs = next_critic_obs.flatten(0, 1)
            estimation_loss, bt_loss = self.actor.estimator.update(obs_history, next_critic_obs, lr=self.learning_rate)

            # --- PPO surrogate + value losses ---
            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))  # type: ignore
            surrogate = -torch.squeeze(batch.advantages) * ratio  # type: ignore
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(  # type: ignore
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

            # Gradient step for the PPO actor/critic (estimator params receive no gradient: detached).
            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            mean_estimation_loss += estimation_loss
            mean_bt_loss += bt_loss

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        mean_estimation_loss /= num_updates
        mean_bt_loss /= num_updates

        self.storage.clear()

        return {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "estimation": mean_estimation_loss,
            "barlow_twins": mean_bt_loss,
        }

    def save(self) -> dict:
        """Return a dict of all models and optimizers for saving (incl. the estimator optimizer)."""
        saved_dict = super().save()
        saved_dict["estimator_optimizer_state_dict"] = self._raw_actor.estimator.optimizer.state_dict()
        return saved_dict

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        """Load models/optimizers from a saved dict (incl. the estimator optimizer)."""
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        if (load_cfg is None or load_cfg.get("optimizer")) and "estimator_optimizer_state_dict" in loaded_dict:
            self._raw_actor.estimator.optimizer.load_state_dict(loaded_dict["estimator_optimizer_state_dict"])
        return load_iteration

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> "HIMPPO":
        """Construct the HIM-PPO algorithm with a HIM actor, MLP critic and HIM rollout storage."""
        # Resolve class callables.
        alg_class: type[HIMPPO] = resolve_callable(cfg["algorithm"].pop("class_name"))  # type: ignore
        actor_class: type[HIMActor] = resolve_callable(cfg["actor"].pop("class_name"))  # type: ignore
        critic_class: type[MLPModel] = resolve_callable(cfg["critic"].pop("class_name"))  # type: ignore

        # Resolve observation groups.
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], ["actor", "critic"])

        # Initialize the actor (HIM) and critic (MLP).
        actor: HIMActor = actor_class(obs, cfg["obs_groups"], "actor", env.num_actions, **cfg["actor"]).to(device)
        print(f"Actor Model: {actor}")
        critic: MLPModel = critic_class(obs, cfg["obs_groups"], "critic", 1, **cfg["critic"]).to(device)
        print(f"Critic Model: {critic}")

        # Critic observation dimension (for the next-critic-observation buffer).
        critic_obs_groups = cfg["obs_groups"]["critic"]
        critic_obs_dim = sum(obs[group].shape[-1] for group in critic_obs_groups)

        # Initialize the HIM rollout storage.
        storage = HIMRolloutStorage(
            "rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], critic_obs_dim, device
        )

        # Drop algorithm keys that HIM-PPO does not support.
        alg_cfg = dict(cfg["algorithm"])
        alg_cfg.pop("share_cnn_encoders", None)
        if alg_cfg.get("rnd_cfg") is not None:
            print("[WARNING] HIMPPO does not support RND. Ignoring `rnd_cfg`.")
            alg_cfg["rnd_cfg"] = None
        if alg_cfg.get("symmetry_cfg") is not None:
            print("[WARNING] HIMPPO does not support symmetry augmentation. Ignoring `symmetry_cfg`.")
            alg_cfg["symmetry_cfg"] = None

        # Initialize the algorithm.
        alg = alg_class(
            actor,
            critic,
            storage,
            critic_obs_groups=critic_obs_groups,
            device=device,
            **alg_cfg,
            multi_gpu_cfg=cfg["multi_gpu"],
        )

        # Compile the models if requested.
        alg.compile(cfg.get("torch_compile_mode"))

        return alg

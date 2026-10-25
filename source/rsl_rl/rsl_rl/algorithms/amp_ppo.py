# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.env import VecEnv
from rsl_rl.extensions import resolve_rnd_config, resolve_symmetry_config
from rsl_rl.models import MLPModel
from rsl_rl.modules import AMPDiscriminator
from rsl_rl.storage import AMPReplayBuffer, RolloutStorage
from rsl_rl.utils import resolve_callable, resolve_obs_groups


class AMPPPO(PPO):
    """Proximal Policy Optimization with an Adversarial Motion Prior (AMP).

    AMP-PPO augments PPO with an adversarial discriminator that is trained to separate state transitions
    produced by the policy from transitions sampled from a reference motion dataset. The discriminator
    provides a *style reward* that, blended with the task reward, encourages the policy to imitate the style
    of the reference motions without explicit per-step tracking targets.

    The environment is expected to provide, in addition to the standard ``VecEnv`` interface:

    - ``extras["amp_obs"]``: AMP observations for the current step, shape (num_envs, amp_observation_size).
    - ``collect_reference_motions(n)``: sampler returning ``n`` expert AMP observations, shape (n, amp_observation_size).
    - ``amp_observation_size``: dimension of a (history-stacked) AMP observation.

    Reference:
        - Peng et al. "AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control." (2021).
    """

    discriminator: AMPDiscriminator
    """The AMP discriminator."""

    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        discriminator: AMPDiscriminator,
        storage: RolloutStorage,
        amp_cfg: dict,
        device: str = "cpu",
        **ppo_kwargs,
    ) -> None:
        """Initialize AMP-PPO on top of PPO and set up the discriminator and replay buffer.

        Args:
            actor: The actor model.
            critic: The critic model.
            discriminator: The AMP discriminator.
            storage: The rollout storage.
            amp_cfg: AMP-specific configuration (reward blending and discriminator loss coefficients).
            device: The device to use.
            **ppo_kwargs: Keyword arguments forwarded to :class:`PPO`.
        """
        super().__init__(actor, critic, storage, device=device, **ppo_kwargs)

        # Discriminator and its replay buffer of past agent AMP observations
        self.discriminator = discriminator.to(self.device)
        amp_obs_dim = self.discriminator.num_amp_obs
        self.replay_buffer = AMPReplayBuffer(amp_obs_dim, amp_cfg.get("replay_buffer_size", 1_000_000), self.device)

        # Train the discriminator jointly with the actor and critic using the shared optimizer
        self.optimizer.add_param_group({"params": self.discriminator.parameters()})

        # AMP hyperparameters
        self.task_reward_coef = amp_cfg.get("task_reward_coef", 0.0)
        self.style_reward_coef = amp_cfg.get("style_reward_coef", 1.0)
        self.discriminator_loss_coef = amp_cfg.get("discriminator_loss_coef", 5.0)
        self.gradient_penalty_coef = amp_cfg.get("gradient_penalty_coef", 5.0)
        self.logit_reg_coef = amp_cfg.get("logit_reg_coef", 0.05)
        self.weight_decay_coef = amp_cfg.get("weight_decay_coef", 1.0e-4)
        self.amp_batch_size = amp_cfg.get("amp_batch_size", 4096)

        # Sampler of expert AMP observations from the reference motion dataset. Bound in ``construct_algorithm``.
        self.collect_reference_motions = None
        # Running mean of the most recent style reward (for logging).
        self._last_mean_style_reward = 0.0

    def process_env_step(
        self, obs, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> None:
        """Replace the task reward with the AMP-blended reward and record the agent AMP observation."""
        amp_obs = extras["amp_obs"]
        # Style reward from the discriminator (no gradient; rollout runs under inference mode).
        style_reward = self.discriminator.predict_style_reward(amp_obs)
        self._last_mean_style_reward = style_reward.mean().item()
        # Blend task and style rewards.
        blended_rewards = self.task_reward_coef * rewards + self.style_reward_coef * style_reward
        # Store the agent AMP observation for the discriminator update.
        self.replay_buffer.insert(amp_obs)
        # Hand off to PPO (records the transition and applies time-out bootstrapping to the blended reward).
        super().process_env_step(obs, blended_rewards, dones, extras)

    def update(self) -> dict[str, float]:
        """Run PPO optimization epochs while jointly training the AMP discriminator."""
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        mean_rnd_loss = 0 if self.rnd else None
        mean_symmetry_loss = 0 if self.symmetry else None
        # AMP losses
        mean_amp_loss = 0
        mean_grad_pen = 0
        mean_expert_acc = 0
        mean_agent_acc = 0

        # Get mini-batch generator
        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)

            if self.symmetry:
                self.symmetry.augment_batch(batch, original_batch_size)

            # Recompute actions log prob and entropy for the current batch of transitions
            self.actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
            distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
            entropy = self.actor.output_entropy[:original_batch_size]

            # KL-based adaptive learning rate
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)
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

            # Surrogate loss
            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))
            surrogate = -torch.squeeze(batch.advantages) * ratio
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

            # RND loss
            rnd_loss = self.rnd.compute_loss(batch.observations[:original_batch_size]) if self.rnd else None

            # Symmetry loss
            if self.symmetry:
                symmetry_loss = self.symmetry.compute_loss(self.actor, batch, original_batch_size)
                if self.symmetry.use_mirror_loss:
                    loss = loss + self.symmetry.mirror_loss_coeff * symmetry_loss

            # ----- AMP discriminator loss -----
            agent_amp_obs = self.replay_buffer.sample(self.amp_batch_size)
            expert_amp_obs = self.collect_reference_motions(self.amp_batch_size).to(self.device)
            # Update the running normalizer on the combined samples
            self.discriminator.update_normalization(torch.cat([agent_amp_obs, expert_amp_obs], dim=0))

            expert_logits = self.discriminator(expert_amp_obs)
            agent_logits = self.discriminator(agent_amp_obs)
            # Least-squares GAN prediction loss (expert -> +1, agent -> -1)
            expert_loss = (expert_logits - 1.0).pow(2).mean()
            agent_loss = (agent_logits + 1.0).pow(2).mean()
            amp_loss = 0.5 * (expert_loss + agent_loss)
            grad_pen = self.discriminator.compute_grad_penalty(expert_amp_obs)
            logit_reg = self.discriminator.logit_weight_norm()
            weight_decay = self.discriminator.trunk_weight_norm()
            discriminator_loss = (
                self.discriminator_loss_coef * amp_loss
                + self.gradient_penalty_coef * grad_pen
                + self.logit_reg_coef * logit_reg
                + self.weight_decay_coef * weight_decay
            )
            loss = loss + discriminator_loss

            # Optimization step (actor, critic, and discriminator share the optimizer)
            self.optimizer.zero_grad()
            loss.backward()
            if self.rnd:
                self.rnd.optimizer.zero_grad()
                rnd_loss.backward()

            if self.is_multi_gpu:
                self.reduce_parameters()

            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if self.rnd:
                self.rnd.optimizer.step()

            # Store the losses
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()
            mean_amp_loss += amp_loss.item()
            mean_grad_pen += grad_pen.item()
            # Discriminator accuracy: expert logits should be positive, agent logits negative
            mean_expert_acc += (expert_logits > 0).float().mean().item()
            mean_agent_acc += (agent_logits < 0).float().mean().item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates
        mean_amp_loss /= num_updates
        mean_grad_pen /= num_updates
        mean_expert_acc /= num_updates
        mean_agent_acc /= num_updates

        loss_dict = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "amp": mean_amp_loss,
            "amp_grad_pen": mean_grad_pen,
            "amp_expert_acc": mean_expert_acc,
            "amp_agent_acc": mean_agent_acc,
            "amp_style_reward": self._last_mean_style_reward,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        self.storage.clear()

        return loss_dict

    def train_mode(self) -> None:
        """Set train mode for learnable models."""
        super().train_mode()
        self.discriminator.train()

    def eval_mode(self) -> None:
        """Set evaluation mode for learnable models."""
        super().eval_mode()
        self.discriminator.eval()

    def save(self) -> dict:
        """Return a dict of all models for saving (including the discriminator)."""
        saved_dict = super().save()
        saved_dict["discriminator_state_dict"] = self.discriminator.state_dict()
        return saved_dict

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        """Load specified models from a saved dict (including the discriminator)."""
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        if "discriminator_state_dict" in loaded_dict:
            self.discriminator.load_state_dict(loaded_dict["discriminator_state_dict"], strict=strict)
        return load_iteration

    @staticmethod
    def construct_algorithm(obs, env: VecEnv, cfg: dict, device: str) -> "AMPPPO":
        """Construct the AMP-PPO algorithm."""
        # Resolve class callables
        alg_class: type[AMPPPO] = resolve_callable(cfg["algorithm"].pop("class_name"))
        actor_class: type[MLPModel] = resolve_callable(cfg["actor"].pop("class_name"))
        critic_class: type[MLPModel] = resolve_callable(cfg["critic"].pop("class_name"))

        # Resolve observation groups
        default_sets = ["actor", "critic"]
        if "rnd_cfg" in cfg["algorithm"] and cfg["algorithm"]["rnd_cfg"] is not None:
            default_sets.append("rnd_state")
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets)

        # Resolve RND and symmetry configs if used
        cfg["algorithm"] = resolve_rnd_config(cfg["algorithm"], obs, cfg["obs_groups"], env)
        cfg["algorithm"] = resolve_symmetry_config(cfg["algorithm"], env)

        # Initialize actor and critic
        actor: MLPModel = actor_class(obs, cfg["obs_groups"], "actor", env.num_actions, **cfg["actor"]).to(device)
        print(f"Actor Model: {actor}")
        if cfg["algorithm"].pop("share_cnn_encoders", None):
            cfg["critic"]["cnns"] = actor.cnns
        critic: MLPModel = critic_class(obs, cfg["obs_groups"], "critic", 1, **cfg["critic"]).to(device)
        print(f"Critic Model: {critic}")

        # Resolve the AMP-providing environment (unwrap Isaac Lab / other vec-env wrappers)
        amp_env = getattr(env, "unwrapped", env)
        amp_obs_dim = amp_env.amp_observation_size

        # Initialize the discriminator
        discriminator_cfg = cfg["discriminator"]
        discriminator_cfg.pop("class_name", None)
        discriminator = AMPDiscriminator(amp_obs_dim, **discriminator_cfg).to(device)
        print(f"Discriminator Model: {discriminator}")

        # Initialize the storage
        storage = RolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device)

        # Pop AMP-specific config and initialize the algorithm
        amp_cfg = cfg["algorithm"].pop("amp_cfg")
        alg: AMPPPO = alg_class(
            actor,
            critic,
            discriminator,
            storage,
            amp_cfg=amp_cfg,
            device=device,
            **cfg["algorithm"],
            multi_gpu_cfg=cfg["multi_gpu"],
        )
        # Bind the reference-motion sampler from the environment
        alg.collect_reference_motions = amp_env.collect_reference_motions

        # Compile the algorithm's models if requested
        alg.compile(cfg.get("torch_compile_mode"))

        return alg

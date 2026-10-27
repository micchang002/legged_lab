# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rollout storage for the Hybrid Internal Model (HIM) algorithm.

The HIM estimator is trained to predict, from the observation history at step ``t``, quantities derived from the
*next* critic observation (the ground-truth base velocity and the next one-step observation). This storage extends the
standard :class:`~rsl_rl.storage.RolloutStorage` to additionally record the next critic observation for every
transition and to surface it (aligned with the shuffled mini-batch indices) in the mini-batch generator.
"""

from __future__ import annotations

import torch
from collections.abc import Generator

from rsl_rl.storage.rollout_storage import RolloutStorage


class HIMRolloutStorage(RolloutStorage):
    """Rollout storage that also tracks the next critic observation per transition."""

    class Transition(RolloutStorage.Transition):
        """Transition container with an extra field for the next critic observation."""

        def __init__(self) -> None:
            super().__init__()
            self.next_critic_observations: torch.Tensor | None = None

    def __init__(
        self,
        training_type: str,
        num_envs: int,
        num_transitions_per_env: int,
        obs,
        actions_shape,
        critic_obs_dim: int,
        device: str = "cpu",
    ) -> None:
        """Allocate the base buffers plus the next-critic-observation buffer."""
        super().__init__(training_type, num_envs, num_transitions_per_env, obs, actions_shape, device)
        self.critic_obs_dim = critic_obs_dim
        self.next_critic_observations = torch.zeros(
            num_transitions_per_env, num_envs, critic_obs_dim, device=self.device
        )

    def add_transition(self, transition: "HIMRolloutStorage.Transition") -> None:
        """Record the next critic observation, then delegate to the base storage."""
        if transition.next_critic_observations is None:
            raise ValueError("HIMRolloutStorage requires `next_critic_observations` to be set on the transition.")
        # Copy at the current write cursor *before* the base class increments ``self.step``.
        self.next_critic_observations[self.step].copy_(transition.next_critic_observations)
        super().add_transition(transition)

    def mini_batch_generator(
        self, num_mini_batches: int, num_epochs: int = 8
    ) -> Generator[RolloutStorage.Batch, None, None]:
        """Yield shuffled feedforward mini-batches including the next critic observations."""
        if self.training_type != "rl":
            raise ValueError("This function is only available for reinforcement learning training.")
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        indices = torch.randperm(num_mini_batches * mini_batch_size, requires_grad=False, device=self.device)

        # Flatten the data.
        observations = self.observations.flatten(0, 1)
        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        old_distribution_params = tuple(p.flatten(0, 1) for p in self.distribution_params)  # type: ignore
        next_critic_observations = self.next_critic_observations.flatten(0, 1)

        for _ in range(num_epochs):
            for i in range(num_mini_batches):
                start = i * mini_batch_size
                stop = (i + 1) * mini_batch_size
                batch_idx = indices[start:stop]

                batch = RolloutStorage.Batch(
                    observations=observations[batch_idx],  # type: ignore
                    actions=actions[batch_idx],
                    values=values[batch_idx],
                    advantages=advantages[batch_idx],
                    returns=returns[batch_idx],
                    old_actions_log_prob=old_actions_log_prob[batch_idx],
                    old_distribution_params=tuple(p[batch_idx] for p in old_distribution_params),
                )
                # Attach the HIM-specific field (aligned with the same shuffled indices).
                batch.next_critic_observations = next_critic_observations[batch_idx]
                yield batch

    def recurrent_mini_batch_generator(
        self, num_mini_batches: int, num_epochs: int = 8
    ) -> Generator[RolloutStorage.Batch, None, None]:
        """Yield trajectory mini-batches including the next critic observations of the same envs.

        The next critic observations are not padded: like the actions, they keep the ``(time, env)`` layout of the
        mini-batch's envs, which is the layout of the unpadded trajectories.
        """
        mini_batch_size = self.num_envs // num_mini_batches
        for i, batch in enumerate(super().recurrent_mini_batch_generator(num_mini_batches, num_epochs)):
            start = (i % num_mini_batches) * mini_batch_size
            batch.next_critic_observations = self.next_critic_observations[:, start : start + mini_batch_size]
            yield batch

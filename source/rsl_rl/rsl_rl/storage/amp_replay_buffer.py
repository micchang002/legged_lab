# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import torch


class AMPReplayBuffer:
    """Circular replay buffer of agent AMP observations.

    Past agent AMP observations are retained across rollouts and mixed into the discriminator update. This
    experience replay prevents the discriminator from overfitting to the most recent policy and stabilizes
    adversarial training (Peng et al. 2021).
    """

    def __init__(self, obs_dim: int, capacity: int, device: str = "cpu") -> None:
        """Initialize the replay buffer.

        Args:
            obs_dim: Dimension of a (history-stacked) AMP observation.
            capacity: Maximum number of AMP observations to store.
            device: Device on which the buffer is allocated.
        """
        self.obs_dim = obs_dim
        self.capacity = capacity
        self.device = device

        self.buffer = torch.zeros((capacity, obs_dim), device=device)
        self.position = 0
        self.size = 0

    def insert(self, amp_obs: torch.Tensor) -> None:
        """Insert a batch of AMP observations, overwriting the oldest entries when full.

        Args:
            amp_obs: AMP observations to store. Shape is (N, obs_dim).
        """
        num_samples = amp_obs.shape[0]
        # Only the most recent ``capacity`` samples can be kept.
        if num_samples >= self.capacity:
            self.buffer.copy_(amp_obs[-self.capacity :])
            self.position = 0
            self.size = self.capacity
            return

        end = self.position + num_samples
        if end <= self.capacity:
            self.buffer[self.position : end] = amp_obs
        else:
            first = self.capacity - self.position
            self.buffer[self.position :] = amp_obs[:first]
            self.buffer[: end - self.capacity] = amp_obs[first:]
        self.position = end % self.capacity
        self.size = min(self.size + num_samples, self.capacity)

    def sample(self, batch_size: int) -> torch.Tensor:
        """Sample a random batch (with replacement) of stored AMP observations.

        Args:
            batch_size: Number of AMP observations to sample.

        Returns:
            Sampled AMP observations. Shape is (batch_size, obs_dim).
        """
        indexes = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.buffer[indexes]

    def __len__(self) -> int:
        return self.size

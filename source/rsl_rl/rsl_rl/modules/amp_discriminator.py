# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.modules.normalization import EmpiricalNormalization
from rsl_rl.utils import resolve_nn_activation


class AMPDiscriminator(nn.Module):
    """Adversarial Motion Prior (AMP) discriminator.

    The discriminator learns to separate state transitions produced by the policy ("agent" samples) from
    transitions sampled from a reference motion dataset ("expert" samples). A single AMP observation already
    stacks ``num_amp_observations`` consecutive frames, so one input vector encodes a transition and no
    explicit pairing of states is required.

    The module follows the least-squares formulation of Peng et al. "AMP: Adversarial Motion Priors for
    Stylized Physics-Based Character Control" (2021): the discriminator outputs a raw scalar (no output
    activation) trained with targets ``+1`` for expert and ``-1`` for agent samples. The style reward used by
    the policy is ``max(0, 1 - 0.25 * (D - 1) ** 2)`` scaled by ``reward_scale``.

    Reference:
        - Peng et al. "AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control." (2021).
    """

    def __init__(
        self,
        num_amp_obs: int,
        hidden_dims: list[int] | tuple[int, ...] = (1024, 512),
        activation: str = "relu",
        reward_scale: float = 2.0,
        obs_normalization: bool = True,
    ) -> None:
        """Initialize the discriminator.

        Args:
            num_amp_obs: Dimension of a (history-stacked) AMP observation.
            hidden_dims: Hidden layer dimensions of the discriminator trunk.
            activation: Activation function used between hidden layers.
            reward_scale: Scale applied to the computed style reward.
            obs_normalization: Whether to apply running normalization to the AMP observations.
        """
        super().__init__()

        self.num_amp_obs = num_amp_obs
        self.reward_scale = reward_scale

        # Running normalization shared between agent and expert AMP observations.
        self.normalizer = EmpiricalNormalization(num_amp_obs) if obs_normalization else nn.Identity()

        # Build the trunk (hidden layers) and a separate linear head so the head weights can be regularized.
        activation_mod = resolve_nn_activation(activation)
        layers: list[nn.Module] = []
        in_dim = num_amp_obs
        for dim in hidden_dims:
            layers.append(nn.Linear(in_dim, dim))
            layers.append(activation_mod)
            in_dim = dim
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim, 1)

    def forward(self, amp_obs: torch.Tensor) -> torch.Tensor:
        """Return the raw discriminator logits for the given AMP observations."""
        x = self.normalizer(amp_obs)
        return self.head(self.trunk(x))

    def update_normalization(self, amp_obs: torch.Tensor) -> None:
        """Update the AMP observation normalizer (no-op when normalization is disabled or in eval mode)."""
        if isinstance(self.normalizer, EmpiricalNormalization):
            self.normalizer.update(amp_obs)

    def predict_style_reward(self, amp_obs: torch.Tensor) -> torch.Tensor:
        """Compute the AMP style reward for a batch of agent AMP observations.

        Args:
            amp_obs: Agent AMP observations. Shape is (N, num_amp_obs).

        Returns:
            Style reward. Shape is (N,).
        """
        with torch.no_grad():
            logits = self.forward(amp_obs)
            reward = torch.clamp(1.0 - 0.25 * (logits - 1.0) ** 2, min=0.0)
            reward = self.reward_scale * reward
        return reward.squeeze(-1)

    def compute_grad_penalty(self, expert_amp_obs: torch.Tensor) -> torch.Tensor:
        """Compute the gradient penalty on expert AMP observations.

        Penalizes the squared norm of the discriminator's input gradient toward zero, which regularizes the
        discriminator and stabilizes adversarial training.
        """
        expert_amp_obs = expert_amp_obs.detach().clone().requires_grad_(True)
        logits = self.forward(expert_amp_obs)
        grad = torch.autograd.grad(
            outputs=logits,
            inputs=expert_amp_obs,
            grad_outputs=torch.ones_like(logits),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        return grad.pow(2).sum(dim=-1).mean()

    def logit_weight_norm(self) -> torch.Tensor:
        """Squared L2 norm of the output (logit) layer weights, used for logit regularization."""
        return torch.sum(torch.square(self.head.weight))

    def trunk_weight_norm(self) -> torch.Tensor:
        """Squared L2 norm of the trunk weights, used for weight decay."""
        return sum(torch.sum(torch.square(m.weight)) for m in self.trunk if isinstance(m, nn.Linear))

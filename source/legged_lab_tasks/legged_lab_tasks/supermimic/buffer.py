# Copyright (c) 2026, ETH Zurich, Chong Zhang (supermimic_vibed, MIT License).
# SPDX-License-Identifier: MIT

"""Fixed-size GPU replay buffer of simulator transitions, laid out as (time, env).

From `supermimic_vibed <https://github.com/zita-ch/supermimic_vibed>`_ ``supermimic/buffer.py``, with the field sizes
as arguments and task-specific fields (``extra_fields``).
"""

from __future__ import annotations

import torch


class ReplayBuffer:
    def __init__(self, T: int, N: int, state_dim: int, action_dim: int, xi_dim: int, device: str,
                 extra_fields: dict[str, tuple] | None = None):
        """``extra_fields`` maps further per-step fields to their ``(shape, dtype)``, as the built-in ones."""
        self.T, self.N, self.device = T, N, device
        fields = {
            "s": (state_dim, torch.float32),
            "s1": (state_dim, torch.float32),
            "a": (action_dim, torch.float32),
            "a_prev": (action_dim, torch.float32),
            "xi": (xi_dim, torch.float32),
            "f": ((), torch.long),
            "ep_step": ((), torch.int32),
            "done": ((), torch.bool),
            **(extra_fields or {}),
        }
        self.data = {}
        for k, (shape, dt) in fields.items():
            shp = (T, N) + ((shape,) if isinstance(shape, int) else shape)
            self.data[k] = torch.zeros(shp, dtype=dt, device=device)
        self.ptr, self.size = 0, 0

    def add(self, tr: dict):
        for k in self.data:
            if k in tr:  # fields a task does not use stay zero
                self.data[k][self.ptr] = tr[k]
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        """Map age-ordered time index (0 = oldest) to the storage row."""
        return (self.ptr - self.size + age) % self.T

    def sample_windows(self, B: int, k: int, keys=("s", "s1", "a", "xi", "done")):
        """k-step windows of the fields ``keys`` (with ``done``); returns dict of (B, k, ...) tensors and a validity
        mask (B, k)."""
        if k < 1 or k > self.size:
            raise ValueError(f"Cannot sample {k}-step windows from {self.size} buffered steps")
        t0 = torch.randint(0, self.size - k + 1, (B,), device=self.device)
        env = torch.randint(0, self.N, (B,), device=self.device)
        ages = t0.unsqueeze(-1) + torch.arange(k, device=self.device)
        rows = self._row(ages)
        e = env.unsqueeze(-1).expand_as(rows)
        out = {key: self.data[key][rows, e] for key in {*keys, "done"}}
        # transition j is valid if no episode ended at transitions 0..j-1
        d = out["done"].float()
        out["mask"] = torch.cumprod(torch.cat((torch.ones(B, 1, device=self.device), 1 - d[:, :-1]), -1), -1)
        return out

    def sample_starts(self, B: int, hist: int, keys=("s", "a_prev", "xi", "f"), hist_keys=None):
        """Start points for imagination (fields ``keys``) plus their observation history (fields ``hist_keys``,
        default ``keys``; oldest first)."""
        age = torch.randint(0, self.size, (B,), device=self.device)
        env = torch.randint(0, self.N, (B,), device=self.device)
        row = self._row(age)
        ep_step = self.data["ep_step"][row, env].long()
        back = torch.arange(hist - 1, -1, -1, device=self.device)  # hist-1 ... 0
        back = torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1))  # stay inside the episode
        back = torch.minimum(back, age.unsqueeze(-1))  # stay inside the buffer
        hrows = self._row(age.unsqueeze(-1) - back)
        henv = env.unsqueeze(-1).expand_as(hrows)
        start = {k: self.data[k][row, env] for k in keys}
        hist_d = {k: self.data[k][hrows, henv] for k in (keys if hist_keys is None else hist_keys)}
        return start, hist_d

# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""SuperMimic (arXiv 2610.28480) on the ``h2_track`` task: a differentiable world model fit to simulator
transitions, and a policy trained by backpropagation through imagined rollouts.

Ported from the unofficial reproduction `supermimic_vibed <https://github.com/zita-ch/supermimic_vibed>`_ (MIT, Chong
Zhang). The modules import the simulator's USD and Isaac Lab APIs, so import them after launching the app; the
training script is ``scripts/supermimic/train.py``.
"""

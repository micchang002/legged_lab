# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""H2 tracking environment: the H2 HIM AMP environment (terminal AMP states before reset, per-robot motion class).

On the plane every robot gets ``cfg.amp_default_class``, the single tracked clip.
"""

from ..h2_him.amp_env import H2HIMAMPEnv


class H2TrackAMPEnv(H2HIMAMPEnv):
    pass

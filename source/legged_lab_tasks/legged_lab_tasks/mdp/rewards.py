# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward functions of the quadruped HIM tasks (Go2, A1 parkour).

Contains the RENet (Zhang et al., 2025) goal-yaw velocity-tracking reward and joint-energy penalty, plus the ports of
the NTU thesis legged_gym Go1 rewards that have no off-the-shelf Isaac Lab equivalent (e.g. the gait-symmetry reward).
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.managers.manager_term_cfg import RewardTermCfg
from isaaclab.sensors import ContactSensor, RayCaster

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def track_lin_vel_goal_yaw(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    r"""Goal-yaw linear-velocity tracking reward with zero-command support (RENet Eq. 6).

    .. math::

        r = \begin{cases}
            \dfrac{\min(\langle v, n_{yaw} \rangle, c_x)}{c_x + 10^{-5}}, & c_x \neq 0 \\
            \dfrac{1}{1 + \lVert v \rVert}, & c_x = 0
        \end{cases}
        \qquad n_{yaw} = (\cos c_{yaw}, \sin c_{yaw})

    where :math:`c_x` is the forward-speed command, :math:`c_{yaw}` the target yaw in the world frame (the heading
    target of the velocity command term) and :math:`v` the planar root velocity in the world frame. Overshooting the
    commanded speed is not penalized; a zero command rewards standing still.

    The command term must be a :class:`~isaaclab.envs.mdp.UniformVelocityCommand` with ``heading_command=True``.
    """
    asset: Articulation = env.scene["robot"]
    term = env.command_manager.get_term(command_name)
    cx = term.command[:, 0]
    vel_xy = asset.data.root_lin_vel_w[:, :2]
    n_yaw = torch.stack((torch.cos(term.heading_target), torch.sin(term.heading_target)), dim=-1)
    moving_reward = torch.minimum(torch.sum(vel_xy * n_yaw, dim=-1), cx) / (cx + 1e-5)
    standing_reward = 1.0 / (1.0 + torch.norm(vel_xy, dim=-1))
    return torch.where(cx == 0.0, standing_reward, moving_reward)


def track_lin_vel_y_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward tracking of the lateral (base-frame y) velocity command using an exponential kernel.

    Complements :func:`track_lin_vel_goal_yaw`, which only rewards velocity along the target-yaw direction.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    lin_vel_error = torch.square(env.command_manager.get_command(command_name)[:, 1] - asset.data.root_lin_vel_b[:, 1])
    return torch.exp(-lin_vel_error / std**2)


def track_lin_vel_xy_clipped_exp(
    env: ManagerBasedRLEnv,
    std: float,
    clip: float = 0.1,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """WMP ``tracking_lin_vel``: exponential xy tracking with the base velocity clipped towards the command.

    Each velocity component is clipped to at most ``clip`` beyond the command in its own direction (and left
    unbounded in the opposite direction), so overshooting the command by more than ``clip`` is not penalized further.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)[:, :2]
    upper = torch.where(command < 0, torch.full_like(command, 1e5), command + clip)
    lower = torch.where(command > 0, torch.full_like(command, -1e5), command - clip)
    lin_vel = torch.clip(asset.data.root_lin_vel_b[:, :2], lower, upper)
    lin_vel_error = torch.sum(torch.square(command - lin_vel), dim=1)
    return torch.exp(-lin_vel_error / std**2)


def undesired_contacts_current(env: ManagerBasedRLEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """WMP ``collision``: number of selected bodies whose current net contact force exceeds ``threshold``.

    Unlike :func:`isaaclab.envs.mdp.undesired_contacts`, only the latest force is used (no max over the history).
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids]
    return torch.sum(torch.norm(forces, dim=-1) > threshold, dim=1)


def stuck(
    env: ManagerBasedRLEnv, command_name: str = "base_velocity", command_threshold: float = 0.2
) -> torch.Tensor:
    """WM_loco stuck indicator: forward command > ``command_threshold`` and absolute forward speed < 0.1 m/s.

    WM_loco Go2 uses ``command > 0.2``; WMP ``a1_amp`` uses ``|command| > 0.1``, which equals ``command > 0.1`` for
    forward-only commands.
    """
    command = env.command_manager.get_command(command_name)[:, 0]
    velocity = env.scene["robot"].data.root_lin_vel_b[:, 0]
    return ((command > command_threshold) & (velocity.abs() < 0.1)).float()


def joint_energy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    r"""Penalize mechanical joint power :math:`\sum_j |\tau_j \dot{q}_j|` (RENet "joint energy" penalty)."""
    asset: Articulation = env.scene[asset_cfg.name]
    power = asset.data.applied_torque[:, asset_cfg.joint_ids] * asset.data.joint_vel[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(power), dim=1)


def joint_deviation_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize joint positions that deviate from the default one using an L2 (squared) kernel.

    L2 variant of :func:`isaaclab.envs.mdp.joint_deviation_l1`. Used as the Go2 HIM "stand-nice" posture penalty
    (penalizing deviation from the default standing joint configuration).
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # compute deviation from the default joint positions
    angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(angle), dim=1)


class ActionSmoothness(ManagerTermBase):
    r"""Penalize the second difference of the actions, :math:`\lVert a_t - 2 a_{t-1} + a_{t-2} \rVert^2` (the
    "smoothness" term of DreamWaQ and the legged parkour works).

    :func:`isaaclab.envs.mdp.action_rate_l2` penalizes the first difference; this term penalizes its change, i.e.
    jerky actions. The action manager keeps only :math:`a_t` and :math:`a_{t-1}`, so the term stores :math:`a_{t-2}`;
    it is zeroed on reset, as the action manager zeroes its actions.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._prev_prev_action = torch.zeros_like(env.action_manager.prev_action)

    def reset(self, env_ids: torch.Tensor | None = None):
        self._prev_prev_action[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        action, prev_action = env.action_manager.action, env.action_manager.prev_action
        smoothness = torch.sum(torch.square(action - 2 * prev_action + self._prev_prev_action), dim=1)
        self._prev_prev_action[:] = prev_action
        return smoothness


def base_height_l2_clipped(
    env: ManagerBasedRLEnv,
    target_height: float,
    sensor_cfg: SceneEntityCfg | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    clip_height: float = 1.0,
) -> torch.Tensor:
    """Penalize base height from a target (terrain-relative), robust to missed scanner rays.

    This is a thesis-faithful replacement for :func:`isaaclab.envs.mdp.base_height_l2`. Two differences make it safe
    and match legged_gym's ``_reward_base_height``:

    1. **Inf-safe terrain height**: Isaac Lab's ray-caster fills *missed* rays with ``inf``. Averaging those (as the
       stock reward does) yields ``inf`` -> ``inf`` reward -> ``NaN`` advantages -> ``NaN`` policy std. Here the
       terrain height is the mean over **finite (hit) rays only**.
    2. **Clipped height**: the base height (relative to terrain) is clipped to ``[-clip_height, clip_height]`` before
       the squared error, exactly as legged_gym clips ``base_height`` to ``[-1, 1]``. This bounds the penalty when the
       robot falls or jumps.

    Args:
        target_height: Desired base height above the terrain.
        sensor_cfg: Height-scanner sensor. If ``None``, world-frame height is used (flat-terrain assumption).
        asset_cfg: The robot asset.
        clip_height: Clipping bound for the (terrain-relative) base height. Defaults to 1.0.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    base_z = asset.data.root_pos_w[:, 2]
    if sensor_cfg is not None:
        sensor: RayCaster = env.scene[sensor_cfg.name]
        hits_z = sensor.data.ray_hits_w[..., 2]
        finite = torch.isfinite(hits_z)
        # Mean terrain height over hit rays only; if all rays miss, fall back to 0.0 terrain height.
        terrain_z = torch.where(finite, hits_z, torch.zeros_like(hits_z)).sum(dim=1) / finite.sum(dim=1).clamp(min=1)
        height = base_z - terrain_z
    else:
        height = base_z
    height = torch.clamp(height, -clip_height, clip_height)
    return torch.square(height - target_height)


class GaitReward(ManagerTermBase):
    """Penalize deviation from a target inter-leg gait symmetry (thesis ``gait`` reward).

    The reward is the (absolute) sum of squared differences between the thigh+calf joint positions of the leg pairs
    that should move in sync for the chosen gait:

    - ``trot``:  FL~RR and FR~RL (diagonal pairs)
    - ``pace``:  FL~RL and FR~RR (lateral pairs)
    - ``bound``: FL~FR and RL~RR (front/back pairs)
    - ``pronk``: all four legs in sync

    This is a direct port of ``legged_gym``'s ``_reward_gait`` but resolves the per-leg thigh/calf joint indices **by
    name** (``FL_thigh_joint``, ``FL_calf_joint``, ...) so it is robust to Isaac Lab's joint ordering, which differs
    from legged_gym's URDF order.

    The returned value is a penalty magnitude (>= 0); apply a negative weight (thesis uses ``-0.01``).
    """

    _LEGS = ("FL", "FR", "RL", "RR")
    _PARTS = ("thigh", "calf")

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        self._asset = env.scene[asset_cfg.name]
        joint_names = self._asset.joint_names

        # Resolve, per leg, the [thigh, calf] joint indices by name.
        self._leg_ids: dict[str, torch.Tensor] = {}
        for leg in self._LEGS:
            ids = []
            for part in self._PARTS:
                key = f"{leg}_{part}"
                matches = [i for i, name in enumerate(joint_names) if key in name]
                if not matches:
                    raise ValueError(
                        f"GaitReward: could not find a joint matching '{key}' among joints {joint_names}."
                    )
                ids.append(matches[0])
            self._leg_ids[leg] = torch.tensor(ids, device=env.device, dtype=torch.long)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        gait_type: str = "trot",
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        q = self._asset.data.joint_pos
        fl = q[:, self._leg_ids["FL"]]
        fr = q[:, self._leg_ids["FR"]]
        rl = q[:, self._leg_ids["RL"]]
        rr = q[:, self._leg_ids["RR"]]

        if gait_type == "trot":
            error = torch.sum(torch.square(fl - rr), dim=1) + torch.sum(torch.square(fr - rl), dim=1)
        elif gait_type == "pace":
            error = torch.sum(torch.square(fl - rl), dim=1) + torch.sum(torch.square(fr - rr), dim=1)
        elif gait_type == "bound":
            error = torch.sum(torch.square(fl - fr), dim=1) + torch.sum(torch.square(rl - rr), dim=1)
        elif gait_type == "pronk":
            error = (
                torch.sum(torch.square(fl - rr), dim=1)
                + torch.sum(torch.square(fl - fr), dim=1)
                + torch.sum(torch.square(fl - rl), dim=1)
            )
        else:
            raise ValueError(f"GaitReward: unknown gait_type '{gait_type}'. Expected trot/pace/bound/pronk.")

        return torch.abs(error)


class ObstacleBoundGait(GaitReward):
    """Bound-gait penalty (FL~FR and RL~RR thigh/calf angles) applied only in a height-difference zone.

    The zones are marked once from the terrain height map (see :func:`.terrain_masks.terrain_height_map`): a
    cell is in a zone when the terrain within ``zone_radius`` of it along x (the course direction) spans more than
    ``height_diff``, i.e. the robot is near a platform edge or a gap. While the root is in a zone on a
    ``terrain_names`` tile, the :class:`GaitReward` ``"bound"`` error is returned: the left and right front legs, and
    the left and right rear legs, are pushed to the same angles, which is a hop. Elsewhere the term is zero.
    Hips are left out because their angles are mirrored between left and right. Apply a negative weight.

    With ``debug_vis`` and a GUI, the zones on ``terrain_names`` tiles are drawn as orange ground tiles, and a sphere
    above each robot turns red while the penalty is active (grey otherwise).
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        from .terrain_masks import terrain_column_mask, terrain_height_map

        self._columns = terrain_column_mask(env, cfg.params.get("terrain_names", ("pit", "gap")))
        heights, self._origin, self._hs = terrain_height_map(env)
        r = max(1, round(cfg.params.get("zone_radius", 0.5) / self._hs))
        pool = lambda h: torch.nn.functional.max_pool2d(h[None, None], (2 * r + 1, 1), stride=1, padding=(r, 0))[0, 0]
        top = pool(heights)
        self._zone = top + pool(-heights) > cfg.params.get("height_diff", 0.3)

        # debug view (GUI only): zone tiles on the selected terrain columns, and a marker above every robot
        self._robot_markers = None
        if cfg.params.get("debug_vis", True) and env.sim.has_gui():
            self._draw_zones(env, top)

    def _draw_zones(self, env: ManagerBasedRLEnv, top: torch.Tensor, stride: int = 2):
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        def material(rgb):
            return sim_utils.PreviewSurfaceCfg(diffuse_color=rgb)

        side = 0.9 * stride * self._hs
        zones = VisualizationMarkers(
            VisualizationMarkersCfg(
                prim_path="/Visuals/ObstacleBoundGait/zones",
                markers={"zone": sim_utils.CuboidCfg(size=(side, side, 0.01), visual_material=material((1.0, 0.5, 0.0)))},
            )
        )
        gen = env.scene.terrain.cfg.terrain_generator
        column = torch.arange(self._zone.shape[1], device=env.device) // round(gen.size[1] / self._hs)
        shown = self._zone & self._columns[column.clamp(max=len(self._columns) - 1)][None, :]
        ix, iy = torch.nonzero(shown[::stride, ::stride], as_tuple=True)
        ix, iy = ix * stride, iy * stride
        # draw at the local top surface so tiles over a gap float at platform height
        points = torch.stack(
            (
                self._origin[0] + (ix + 0.5) * self._hs,
                self._origin[1] + (iy + 0.5) * self._hs,
                top[ix, iy] + 0.02,
            ),
            dim=-1,
        )
        zones.visualize(translations=points)
        print(f"[ObstacleBoundGait] drawing {len(points)} zone tiles (every {stride * self._hs:.1f} m)")

        self._robot_markers = VisualizationMarkers(
            VisualizationMarkersCfg(
                prim_path="/Visuals/ObstacleBoundGait/robots",
                markers={
                    "active": sim_utils.SphereCfg(radius=0.07, visual_material=material((1.0, 0.0, 0.0))),
                    "inactive": sim_utils.SphereCfg(radius=0.03, visual_material=material((0.6, 0.6, 0.6))),
                },
            )
        )

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        terrain_names: tuple[str, ...] = ("pit", "gap"),
        zone_radius: float = 0.5,
        height_diff: float = 0.3,
        debug_vis: bool = True,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        root_pos = self._asset.data.root_pos_w
        ix = torch.floor((root_pos[:, 0] - self._origin[0]) / self._hs).long()
        iy = torch.floor((root_pos[:, 1] - self._origin[1]) / self._hs).long()
        nx, ny = self._zone.shape
        inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        in_zone = inside & self._zone[ix.clamp(0, nx - 1), iy.clamp(0, ny - 1)]
        active = in_zone & self._columns[env.scene.terrain.terrain_types]
        if self._robot_markers is not None:
            above = root_pos + torch.tensor((0.0, 0.0, 0.3), device=root_pos.device)
            self._robot_markers.visualize(translations=above, marker_indices=(~active).int())
        return super().__call__(env, "bound", asset_cfg) * active


##
# WMP a1_amp terrain-specific rewards
##


class FeetEdge(ManagerTermBase):
    """WMP ``feet_edge``: number of feet in contact that stand on a terrain edge, on selected terrains only.

    WMP marks the low-side height-field vertex of every x-direction step taller than
    ``slope_threshold * horizontal_scale`` (the steps its trimesh conversion turns into vertical walls) and dilates
    the mask by one cell along x. Isaac Lab does not keep the height field, so the same mask is rebuilt once here by
    ray casting the terrain mesh at the centres of a ``horizontal_scale`` grid (half a cell off WMP's vertex grid).

    The band is set by ``resolution``, ``edge_side`` and ``dilation`` (defaults: WMP's 0.1 m cells, ``"low"`` and 1,
    a 3-cell band):

    - ``resolution``: cell size of the mask (m). ``None`` uses the terrain's ``horizontal_scale``; a finer value
      (e.g. 0.05 or 0.025) samples the terrain mesh more densely, so the band can be narrower than a terrain cell. The
      step height test stays ``slope_threshold * horizontal_scale`` of the terrain, whatever the resolution.
    - ``edge_side``: the cell marked at each step: ``"low"`` (the cell below the step: the ground in front of a block,
      or the first cell of a hole), ``"high"`` (the cell above it: a block's top edge or a gap's rim), or ``"both"``.
    - ``dilation``: number of cells added on each side of the marked cells along x.

    For example, ``edge_side="high", dilation=0`` keeps only the walkable top cell of every lip, ``resolution`` wide.

    Contact follows WMP's ``contact_filt``: vertical foot force above ``contact_threshold`` in this or the previous
    step. The term is only non-zero for envs on ``terrain_names`` at a terrain level above ``min_level``.

    The WMP reward curriculum is applied inside the term: the value is scaled by a coefficient that goes linearly
    from ``curriculum[2]`` at iteration ``curriculum[0]`` to ``curriculum[3]`` at iteration ``curriculum[1]``, with
    the iteration estimated as ``common_step_counter // num_steps_per_env``.

    With ``debug_vis`` and a GUI, the edge cells on ``terrain_names`` tiles are drawn as magenta ground tiles at their
    own height (cells inside a hole stay hidden in it), and a sphere on every foot turns red while that foot counts.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        from .terrain_masks import terrain_column_mask, terrain_height_map

        sensor_cfg: SceneEntityCfg = cfg.params["sensor_cfg"]
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self._sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
        self._asset: Articulation = env.scene[asset_cfg.name]
        self._sensor_ids = sensor_cfg.body_ids
        self._body_ids = asset_cfg.body_ids
        self._columns = terrain_column_mask(env, cfg.params.get("terrain_names", ("gap", "pit")))
        self._last_contact = torch.zeros(env.num_envs, len(self._body_ids), dtype=torch.bool, device=env.device)

        # rebuild WMP's x_edge_mask from the terrain mesh
        heights, self._origin, self._hs = terrain_height_map(env, cfg.params.get("resolution"))
        step = cfg.params.get("slope_threshold", 0.75) * env.scene.terrain.cfg.terrain_generator.horizontal_scale
        edge_side = cfg.params.get("edge_side", "low")
        dilation = cfg.params.get("dilation", 1)
        if edge_side not in ("low", "high", "both"):
            raise ValueError(f"FeetEdge: edge_side must be 'low', 'high' or 'both', got '{edge_side}'.")
        if dilation < 0:
            raise ValueError(f"FeetEdge: dilation must be >= 0, got {dilation}.")
        # rise[i] is the step from cell i to cell i + 1 along x
        rise = heights[1:] - heights[:-1]
        up, down = rise > step, -rise > step
        edge = torch.zeros_like(heights, dtype=torch.bool)
        if edge_side in ("low", "both"):
            edge[:-1] |= up
            edge[1:] |= down
        if edge_side in ("high", "both"):
            edge[1:] |= up
            edge[:-1] |= down
        for _ in range(dilation):
            grown = edge.clone()
            grown[1:] |= edge[:-1]
            grown[:-1] |= edge[1:]
            edge = grown
        self._edge_mask = edge

        # debug view (GUI only): edge cells on the selected terrain columns, and a marker on every foot
        self._foot_markers = None
        if cfg.params.get("debug_vis", True) and env.sim.has_gui():
            self._draw_edges(env, heights)

    def _draw_edges(self, env: ManagerBasedRLEnv, heights: torch.Tensor):
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        def material(rgb):
            return sim_utils.PreviewSurfaceCfg(diffuse_color=rgb)

        side = 0.9 * self._hs
        edges = VisualizationMarkers(
            VisualizationMarkersCfg(
                prim_path="/Visuals/FeetEdge/edges",
                markers={
                    "edge": sim_utils.CuboidCfg(size=(side, side, 0.01), visual_material=material((1.0, 0.0, 1.0)))
                },
            )
        )
        gen = env.scene.terrain.cfg.terrain_generator
        column = torch.arange(self._edge_mask.shape[1], device=env.device) // round(gen.size[1] / self._hs)
        shown = self._edge_mask & self._columns[column.clamp(max=len(self._columns) - 1)][None, :]
        ix, iy = torch.nonzero(shown, as_tuple=True)
        # each cell at its own height: cells inside a hole stay hidden in it, as no foot can stand there
        points = torch.stack(
            (
                self._origin[0] + (ix + 0.5) * self._hs,
                self._origin[1] + (iy + 0.5) * self._hs,
                heights[ix, iy] + 0.03,
            ),
            dim=-1,
        )
        edges.visualize(translations=points)
        print(f"[FeetEdge] drawing {len(points)} edge cells ({self._hs:.2f} m)")

        self._foot_markers = VisualizationMarkers(
            VisualizationMarkersCfg(
                prim_path="/Visuals/FeetEdge/feet",
                markers={
                    "counted": sim_utils.SphereCfg(radius=0.04, visual_material=material((1.0, 0.0, 0.0))),
                    "free": sim_utils.SphereCfg(radius=0.015, visual_material=material((0.6, 0.6, 0.6))),
                },
            )
        )

    def reset(self, env_ids=None):
        self._last_contact[slice(None) if env_ids is None else env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg,
        terrain_names: tuple[str, ...] = ("gap", "pit"),
        min_level: int = 3,
        contact_threshold: float = 1.0,
        slope_threshold: float = 0.75,
        resolution: float | None = None,
        edge_side: str = "low",
        dilation: int = 1,
        curriculum: tuple[float, float, float, float] | None = (4000, 10000, 0.1, 1.0),
        num_steps_per_env: int = 24,
        debug_vis: bool = True,
    ) -> torch.Tensor:
        contact = self._sensor.data.net_forces_w[:, self._sensor_ids, 2] > contact_threshold
        contact_filt = contact | self._last_contact
        self._last_contact[:] = contact

        feet_xy = self._asset.data.body_pos_w[:, self._body_ids, :2]
        ix = ((feet_xy[..., 0] - self._origin[0]) / self._hs).long().clamp(0, self._edge_mask.shape[0] - 1)
        iy = ((feet_xy[..., 1] - self._origin[1]) / self._hs).long().clamp(0, self._edge_mask.shape[1] - 1)
        feet_at_edge = contact_filt & self._edge_mask[ix, iy]

        terrain = env.scene.terrain
        active = self._columns[terrain.terrain_types] & (terrain.terrain_levels > min_level)
        reward = torch.sum(feet_at_edge, dim=1) * active
        if self._foot_markers is not None:
            counted = (feet_at_edge & active[:, None]).flatten()
            feet_pos = self._asset.data.body_pos_w[:, self._body_ids].reshape(-1, 3)
            self._foot_markers.visualize(translations=feet_pos, marker_indices=(~counted).int())

        if curriculum is not None:
            start, end, coef_start, coef_end = curriculum
            progress = (env.common_step_counter // num_steps_per_env - start) / (end - start)
            progress = min(max(progress, 0.0), 1.0)
            reward = reward * ((1 - progress) * coef_start + progress * coef_end)
        return reward


class FeetBelowGap(ManagerTermBase):
    """Penalize feet that sink below the walkable surface into a gap.

    The terrain height map (see :func:`.terrain_masks.terrain_height_map`) is max-pooled over ``rim_radius`` to
    get the rim height around every cell; a cell is a gap cell when it lies more than ``gap_depth`` below its rim. For
    each foot over a gap cell the term adds how far the bottom of the foot is below the rim,
    ``clamp(rim - (z_foot - foot_radius) - tolerance, 0, max_depth)`` in metres, and sums over the feet.

    Feet over solid ground never count, so platform noise and stair steps do not trigger it, and feet in the air above
    the rim (jumping a gap) are not penalized. ``rim_radius`` must exceed half the widest gap (WMP: 1.0 m at the top
    level) so the rim is found from the middle of a gap. The term is only non-zero for envs on ``terrain_names``.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        from .terrain_masks import terrain_column_mask, terrain_height_map

        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self._asset: Articulation = env.scene[asset_cfg.name]
        self._body_ids = asset_cfg.body_ids
        self._columns = terrain_column_mask(env, cfg.params.get("terrain_names", ("gap",)))

        heights, self._origin, self._hs = terrain_height_map(env)
        r = max(1, round(cfg.params.get("rim_radius", 0.6) / self._hs))
        self._rim = torch.nn.functional.max_pool2d(heights[None, None], 2 * r + 1, stride=1, padding=r)[0, 0]
        self._gap = heights < self._rim - cfg.params.get("gap_depth", 1.0)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        terrain_names: tuple[str, ...] = ("gap",),
        rim_radius: float = 0.6,
        gap_depth: float = 1.0,
        foot_radius: float = 0.02,
        tolerance: float = 0.02,
        max_depth: float = 0.3,
    ) -> torch.Tensor:
        feet = self._asset.data.body_pos_w[:, self._body_ids]
        ix = torch.floor((feet[..., 0] - self._origin[0]) / self._hs).long()
        iy = torch.floor((feet[..., 1] - self._origin[1]) / self._hs).long()
        nx, ny = self._gap.shape
        inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        ix, iy = ix.clamp(0, nx - 1), iy.clamp(0, ny - 1)
        depth = (self._rim[ix, iy] - (feet[..., 2] - foot_radius) - tolerance).clamp(0.0, max_depth)
        depth = depth * (inside & self._gap[ix, iy])
        return depth.sum(dim=1) * self._columns[env.scene.terrain.terrain_types]


def feet_stumble(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    terrain_names: tuple[str, ...] = ("gap", "pit"),
    min_level: int = 3,
) -> torch.Tensor:
    """WMP ``feet_stumble``: any foot whose horizontal contact force exceeds 4x its vertical force.

    Only non-zero for envs on ``terrain_names`` at a terrain level above ``min_level``.
    """
    from .terrain_masks import terrain_column_mask

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids]
    stumble = torch.any(torch.norm(forces[..., :2], dim=-1) > 4 * torch.abs(forces[..., 2]), dim=1)
    terrain = env.scene.terrain
    active = terrain_column_mask(env, terrain_names)[terrain.terrain_types] & (terrain.terrain_levels > min_level)
    return (stumble & active).float()


def cheat(
    env: ManagerBasedRLEnv,
    exclude_terrain_names: tuple[str, ...] = ("rough_flat",),
    max_heading: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """WMP ``cheat``: base yaw more than ``max_heading`` rad off world +x (turning to bypass an obstacle).

    Applies to every terrain except ``exclude_terrain_names``.
    """
    from .terrain_masks import terrain_column_mask

    asset: Articulation = env.scene[asset_cfg.name]
    active = ~terrain_column_mask(env, exclude_terrain_names)[env.scene.terrain.terrain_types]
    return ((asset.data.heading_w.abs() > max_heading) & active).float()

# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Regression checks for hop acceptance, curriculum geometry and AMP interchange."""

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from isaaclab.managers import SceneEntityCfg

from isaaclab_tasks.manager_based.locomotion.velocity.config.go2_hop import mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2_hop.motion import MOTION_JOINTS, write_motion
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2_hop.terrains import (
    HOP_TERRAINS_CFG,
    HopPlatformCfg,
    hop_platform,
    platform_height,
)

from legged_lab_tasks.tasks.manager_based.locomotion.go2_him.rough_env_cfg import Go2HIMRoughEnvCfg
from legged_lab_tasks.tasks.manager_based.locomotion.go2_him.wmp_amp_terrains import TERRAIN_PROPORTIONS


class Scene(dict):
    pass


def make_env():
    data = SimpleNamespace(
        root_pos_w=torch.tensor([[0.0, 0.0, 0.3]]),
        body_pos_w=torch.tensor([[[1.5, -0.2, 0.08], [1.5, 0.2, 0.08], [2.0, -0.2, 0.08], [2.0, 0.2, 0.08]]]),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
        root_lin_vel_w=torch.zeros(1, 3),
        root_ang_vel_b=torch.zeros(1, 3),
    )
    contact_data = SimpleNamespace(net_forces_w=torch.tensor([[[0.0, 0.0, 10.0]] * 4]))
    scene = Scene(robot=SimpleNamespace(data=data), contact_forces=SimpleNamespace(data=contact_data))
    scene.env_origins = torch.zeros(1, 3)
    scene.terrain = SimpleNamespace(terrain_levels=torch.zeros(1, dtype=torch.long))
    return SimpleNamespace(
        scene=scene,
        step_dt=0.02,
        hop_supported=torch.zeros(1, dtype=torch.bool),
        hop_has_flight=torch.zeros(1, dtype=torch.bool),
        hop_air_time=torch.zeros(1),
        hop_landing_time=torch.zeros(1),
    )


def test_wmp_failure_boundaries_and_cfg():
    cfg = Go2HIMRoughEnvCfg()
    assert cfg.scene.terrain.max_init_terrain_level == 0
    assert list(cfg.scene.terrain.terrain_generator.sub_terrains) == list(TERRAIN_PROPORTIONS)
    assert cfg.terminations.base_contact.params["threshold"] == 1.0
    assert cfg.episode_length_s == 20.0
    env = make_env()
    robot = env.scene["robot"].data
    robot.projected_gravity_b[:, 2] = -0.2
    robot.root_pos_w[:, 2] = -0.5
    robot.root_pos_w[:, 1] = 1.8
    assert not mdp.wmp_fallen(env).any() and not mdp.wmp_sideways(env).any()
    robot.projected_gravity_b[:, 2] = -0.19
    assert mdp.wmp_fallen(env).all()
    robot.projected_gravity_b[:, 2] = -1.0
    robot.root_pos_w[:, 2] = -0.51
    assert mdp.wmp_fallen(env).all()
    robot.root_pos_w[:, 1] = -1.81
    assert mdp.wmp_sideways(env).all()


def test_platform_geometry_matches_observed_height():
    cfg = HopPlatformCfg(size=HOP_TERRAINS_CFG.size)
    for level in range(10):
        for offset in (0.001, 0.999):
            meshes, origin = hop_platform((level + offset) / 10, cfg)
            assert meshes[1].bounds[1, 2] == pytest.approx(platform_height(level))
            assert meshes[1].bounds[0, 0] - origin[0] == pytest.approx(1.0)


def test_walk_up_and_spawn_airtime_are_not_hops():
    env = make_env()
    asset = SceneEntityCfg("robot", body_ids=[0, 1, 2, 3])
    sensor = SceneEntityCfg("contact_forces", body_ids=[0, 1, 2, 3])
    env.scene["robot"].data.root_pos_w[:, 0] = 1.0
    env.scene["contact_forces"].data.net_forces_w.zero_()
    for _ in range(10):
        assert not mdp.hop_success(env, asset, sensor).any()
    assert not env.hop_has_flight.any()  # spawn settling cannot qualify
    env.scene["contact_forces"].data.net_forces_w[:, :, 2] = 10
    for _ in range(20):
        assert not mdp.hop_success(env, asset, sensor).any()
    env = make_env()
    mdp.hop_success(env, asset, sensor)
    assert env.hop_supported.all()
    env.scene["robot"].data.root_pos_w[:, 0] = 1.75
    for _ in range(20):
        assert not mdp.hop_success(env, asset, sensor).any()


def test_landing_on_ground_invalidates_flight():
    env = make_env()
    asset = SceneEntityCfg("robot", body_ids=[0, 1, 2, 3])
    sensor = SceneEntityCfg("contact_forces", body_ids=[0, 1, 2, 3])
    env.hop_has_flight[:] = True
    env.scene["robot"].data.body_pos_w[:, :, 2] = 0.0
    mdp.hop_success(env, asset, sensor)
    assert not env.hop_has_flight.any()


def test_success_requires_flight_and_continuous_stable_landing():
    env = make_env()
    asset = SceneEntityCfg("robot", body_ids=[0, 1, 2, 3])
    sensor = SceneEntityCfg("contact_forces", body_ids=[0, 1, 2, 3])
    mdp.hop_success(env, asset, sensor)  # start with ground support before the edge
    env.scene["robot"].data.root_pos_w[:, 0] = 1.0
    env.scene["contact_forces"].data.net_forces_w.zero_()
    for _ in range(5):
        mdp.hop_success(env, asset, sensor)
    assert env.hop_has_flight.all()
    env.scene["contact_forces"].data.net_forces_w[:, :, 2] = 10
    for _ in range(10):
        assert not mdp.hop_success(env, asset, sensor).any()
    env.scene["robot"].data.root_lin_vel_w[:, 0] = 1.0
    assert not mdp.hop_success(env, asset, sensor).any()
    assert env.hop_landing_time.item() == 0
    env.scene["robot"].data.root_lin_vel_w.zero_()
    for _ in range(16):
        success = mdp.hop_success(env, asset, sensor)
    assert success.all()


def test_amp_layout_and_validation(tmp_path):
    frames = np.tile(np.arange(61, dtype=float), (30, 1))
    frames[:, 3:7] = [0, 0, 0, 1]
    frames[1::2, 3:7] *= -1
    path = write_motion(tmp_path, frames, 0.02, terrain_level=3)
    data = json.loads(path.read_text())
    loaded = np.asarray(data["Frames"])
    assert data["FrameDuration"] == 0.02 and data["MotionWeight"] == 1.0
    assert data["JointNames"] == MOTION_JOINTS
    np.testing.assert_array_equal(loaded[:, 7:19], frames[:, 7:19])
    np.testing.assert_array_equal(loaded[:, 31:49], frames[:, 31:49])
    np.testing.assert_array_equal(loaded[:, 6], np.ones(30))
    assert write_motion(tmp_path, frames, 0.02, terrain_level=3) != path
    with pytest.raises(ValueError):
        write_motion(tmp_path, frames[:2], 0.02, terrain_level=0)
    frames[5, 20] = np.nan
    with pytest.raises(ValueError):
        write_motion(tmp_path, frames, 0.02, terrain_level=0)

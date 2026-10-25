# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""WMP AMP interpolation, reward scaling, checkpoint and terminal-transition checks."""

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import copy
import json
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch

import isaaclab_tasks  # noqa: F401

import legged_lab_tasks.tasks  # noqa: F401
from legged_lab_tasks.amp import WMPAMP, MotionLibrary, motion_observation
from legged_lab_tasks.tasks.manager_based.locomotion.go2_him.rough_env_cfg import MOTION_JOINTS, Go2HIMRoughEnvCfg


@pytest.fixture
def motion_dir(tmp_path):
    frames = torch.zeros(40, 61)
    frames[:, 6] = 1
    # Linear trajectories make interpolation at a different control dt exact.
    frames[:, 7:19] = torch.arange(40).unsqueeze(1) * 0.01 + torch.arange(12)
    frames[:, 31:49] = torch.arange(40).unsqueeze(1) * 0.02 + torch.arange(18)
    (tmp_path / "motion.txt").write_text(
        json.dumps({"Frames": frames.tolist(), "FrameDuration": 0.01, "MotionWeight": 1, "JointNames": MOTION_JOINTS})
    )
    return tmp_path


def amp_cfg():
    return dict(
        coefficient=0.5,
        discriminator_hidden_dims=[1024, 512],
        learning_rate=1e-4,
        gradient_penalty=10.0,
        replay_size=128,
        batch_size=32,
    )


def test_motion_interpolation_uses_control_interval(motion_dir):
    motion = MotionLibrary(motion_dir, "cpu", MOTION_JOINTS, dt=0.025)
    pair = motion.sample(64)
    assert pair.shape == (64, 60)
    torch.testing.assert_close(pair[:, 30:42] - pair[:, :12], torch.full((64, 12), 0.025), atol=2e-6, rtol=0)
    torch.testing.assert_close(pair[:, 42:] - pair[:, 12:30], torch.full((64, 18), 0.05), atol=2e-6, rtol=0)


def test_motion_validation(motion_dir):
    path = motion_dir / "motion.txt"
    data = json.loads(path.read_text())
    data["MotionWeight"] = 0
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="positive weight"):
        MotionLibrary(motion_dir, "cpu", MOTION_JOINTS)
    data["MotionWeight"] = 1
    data["JointNames"] = list(reversed(MOTION_JOINTS))
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="joint order"):
        MotionLibrary(motion_dir, "cpu", MOTION_JOINTS)


def test_amp_features_use_named_joint_order_and_absolute_angles():
    data = SimpleNamespace(
        joint_pos=torch.arange(24).reshape(2, 12).float(),
        joint_vel=torch.arange(24).reshape(2, 12).float() + 100,
        root_lin_vel_b=torch.full((2, 3), 200.0),
        root_ang_vel_b=torch.full((2, 3), 300.0),
    )
    ids = list(reversed(range(12)))
    obs = motion_observation(data, ids)
    torch.testing.assert_close(obs[:, :12], data.joint_pos[:, ids])
    torch.testing.assert_close(obs[:, 12:15], data.root_lin_vel_b)
    torch.testing.assert_close(obs[:, 15:18], data.root_ang_vel_b)
    torch.testing.assert_close(obs[:, 18:], data.joint_vel[:, ids])


def test_amp_reward_is_additive_rate_scaled_by_dt(motion_dir):
    motion = MotionLibrary(motion_dir, "cpu", MOTION_JOINTS, dt=0.04)
    amp = WMPAMP(motion, amp_cfg(), "cpu")
    with torch.no_grad():
        for parameter in amp.net.parameters():
            parameter.zero_()
        amp.net[-1].bias.fill_(1)
    pair = motion.sample(8)
    torch.testing.assert_close(amp.reward(pair), torch.full((8,), 0.5 * 0.04))
    with torch.no_grad():
        amp.net[-1].bias.fill_(-1)
    torch.testing.assert_close(amp.reward(pair), torch.zeros(8))


def test_amp_update_and_checkpoint_restore(motion_dir):
    torch.set_num_threads(2)
    motion = MotionLibrary(motion_dir, "cpu", MOTION_JOINTS)
    amp = WMPAMP(motion, amp_cfg(), "cpu")
    pair = motion.sample(32)
    before = [p.detach().clone() for p in amp.net.parameters()]
    result = amp.update(pair)
    assert all(torch.isfinite(torch.tensor(value)) for value in result.values())
    assert any(not torch.equal(a, b) for a, b in zip(before, amp.net.parameters()))
    saved = copy.deepcopy(amp.state_dict())
    restored = WMPAMP(motion, amp_cfg(), "cpu")
    restored.load_state_dict(saved)
    torch.testing.assert_close(restored.reward(pair), amp.reward(pair), rtol=0, atol=0)
    assert restored.optimizer.state_dict()["state"]
    assert restored.size == 0


def test_terminal_amp_transition_does_not_use_reset_state():
    cfg = Go2HIMRoughEnvCfg()
    cfg.scene.num_envs = 2
    cfg.episode_length_s = 0.08
    cfg.scene.terrain.visual_material = None
    cfg.scene.sky_light.spawn.texture_file = None
    env = gym.make("Isaac-Velocity-Rough-Unitree-Go2-HIM-v0", cfg=cfg)
    try:
        raw = env.unwrapped
        env.reset()
        reset_count = 0
        for _ in range(10):
            before = raw.amp_observation().clone()
            _, _, terminated, truncated, extras = env.step(torch.zeros(2, 12, device=raw.device))
            pair = extras["amp_obs"]
            assert pair.shape == (2, 60) and torch.isfinite(pair).all()
            torch.testing.assert_close(pair[:, :30], before)
            done = terminated | truncated
            if done.any():
                ids, terminal = raw._amp_terminal
                torch.testing.assert_close(pair[ids, 30:], terminal)
                assert not torch.allclose(terminal, raw.amp_observation()[ids])
                reset_count += len(ids)
            else:
                torch.testing.assert_close(pair[:, 30:], raw.amp_observation())
        assert reset_count >= 2
    finally:
        env.close()

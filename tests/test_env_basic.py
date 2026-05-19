"""Basic tests for Delay5GSliceEnv-v0."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from delay5g.envs.delay5g_slice_env import Delay5GSliceEnv
from delay5g.utils.config import make_default_config


def make_test_env(**overrides: object) -> Delay5GSliceEnv:
    """Build a small deterministic environment for tests."""

    config_kwargs: dict[str, object] = {
        "max_steps": 5,
        "total_resources": 1.0,
        "seed": 7,
    }
    config_kwargs.update(overrides)
    config = make_default_config(**config_kwargs)
    return Delay5GSliceEnv(config=config)


def test_environment_reset_returns_valid_observation() -> None:
    env = make_test_env()
    observation, info = env.reset(seed=11)

    assert observation.shape == (10,)
    assert env.observation_space.contains(observation)
    assert info["pending_complaints"] == 0
    assert info["alignment_snapshot"]["cumulative_reward"] == 0.0


def test_step_returns_gymnasium_tuple() -> None:
    env = make_test_env()
    env.reset(seed=11)

    observation, reward, terminated, truncated, info = env.step(
        np.array([0.2, 0.5, 0.3], dtype=np.float32)
    )

    assert observation.shape == (10,)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "reward_breakdown" in info


def test_action_is_normalized_internally() -> None:
    env = make_test_env()
    env.reset(seed=11)

    _, _, _, _, info = env.step(np.array([0.4, 0.4, 0.4], dtype=np.float32))

    normalized = info["normalized_allocation"]
    assert np.isclose(np.sum(normalized), 1.0)
    assert np.all(normalized >= 0.0)
    assert np.all(normalized <= 1.0)


def test_complaint_delay_releases_after_expected_steps() -> None:
    env = make_test_env(complaint_delay=2)
    env.reset(seed=11)
    action = np.zeros(3, dtype=np.float32)

    _, _, _, _, info_step_0 = env.step(action)
    _, _, _, _, info_step_1 = env.step(action)
    _, _, _, _, info_step_2 = env.step(action)

    assert info_step_0["released_complaints_count"] == 0
    assert info_step_1["released_complaints_count"] == 0
    assert info_step_2["released_complaints_count"] > 0


def test_episode_terminates_after_max_steps() -> None:
    env = make_test_env(max_steps=3)
    env.reset(seed=11)

    terminated = False
    for _ in range(3):
        _, _, terminated, truncated, _ = env.step(
            np.array([1.0, 0.0, 0.0], dtype=np.float32)
        )
        assert truncated is False

    assert terminated is True

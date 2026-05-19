"""Top-level package and Gymnasium registration for Delay5GSliceEnv-v0."""

from __future__ import annotations

from gymnasium.envs.registration import register

from delay5g.envs.delay5g_slice_env import Delay5GSliceEnv
from delay5g.utils.config import Delay5GConfig, make_default_config

ENV_ID = "Delay5GSliceEnv-v0"

register(
    id=ENV_ID,
    entry_point="delay5g.envs.delay5g_slice_env:Delay5GSliceEnv",
)

__all__ = [
    "Delay5GSliceEnv",
    "Delay5GConfig",
    "ENV_ID",
    "make_default_config",
]

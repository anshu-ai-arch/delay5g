"""Run one episode of Delay5GSliceEnv-v0 with a random policy."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gymnasium as gym
import numpy as np

import delay5g


def main() -> None:
    """Run a single random-policy episode and print step metrics."""

    env = gym.make(delay5g.ENV_ID)
    observation, info = env.reset(seed=42)

    print("Delay5GSliceEnv-v0 random policy run")
    print(f"initial_observation={np.round(observation, 3).tolist()}")
    print(f"initial_info={info}")

    terminated = False
    truncated = False
    step_index = 0
    total_reward = 0.0
    final_info = info

    while not (terminated or truncated):
        action = env.action_space.sample()
        observation, reward, terminated, truncated, final_info = env.step(action)
        total_reward += reward

        print(
            "step="
            f"{step_index} "
            f"reward={reward:.4f} "
            f"action={np.round(action, 3).tolist()} "
            "normalized="
            f"{np.round(final_info['normalized_allocation'], 3).tolist()} "
            "satisfaction="
            f"{np.round(final_info['satisfaction'], 3).tolist()} "
            f"fairness={final_info['reward_breakdown']['fairness_index']:.4f} "
            f"released_complaints={final_info['released_complaints_count']} "
            f"pending_complaints={final_info['pending_complaints_count']}"
        )
        step_index += 1

    print("\nFinal summary")
    print(f"episode_steps={step_index}")
    print(f"total_reward={total_reward:.4f}")
    print(f"final_alignment={final_info['alignment_snapshot']}")

    env.close()


if __name__ == "__main__":
    main()

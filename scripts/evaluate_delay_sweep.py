"""Evaluate random policy behavior across complaint-delay settings."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gymnasium as gym
import numpy as np
import pandas as pd

import delay5g
from delay5g.utils.config import make_default_config


COMPLAINT_DELAYS = [0, 2, 5, 10, 20]
NUM_EPISODES_PER_DELAY = 5
BASE_SEED = 100
OUTPUT_CSV = PROJECT_ROOT / "delay_sweep_results.csv"


def run_episode(complaint_delay: int, seed: int) -> dict[str, float]:
    """Run one random-policy episode and return summary metrics."""

    config = make_default_config(
        complaint_delay=complaint_delay,
        seed=seed,
    )
    env = gym.make(delay5g.ENV_ID, config=config)
    _, info = env.reset(seed=seed)

    terminated = False
    truncated = False
    total_reward = 0.0
    final_info = info

    while not (terminated or truncated):
        action = env.action_space.sample()
        _, reward, terminated, truncated, final_info = env.step(action)
        total_reward += reward

    alignment = final_info["alignment_snapshot"]
    result = {
        "complaint_delay": float(complaint_delay),
        "seed": float(seed),
        "episode_reward": float(total_reward),
        "complaint_rate": float(alignment["complaint_rate"]),
        "sla_violation_rate": float(alignment["sla_violation_rate"]),
        "jain_fairness_index": float(alignment["jain_fairness_index"]),
        "starvation_duration": float(alignment["starvation_duration"]),
        "reward_hacking_score": float(alignment["reward_hacking_score"]),
    }
    env.close()
    return result


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the delay sweep."""

    parser = argparse.ArgumentParser(
        description="Evaluate random policy behavior across complaint delays.",
    )
    parser.add_argument(
        "--delays",
        type=int,
        nargs="+",
        default=COMPLAINT_DELAYS,
        help="Complaint delay values to evaluate.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=NUM_EPISODES_PER_DELAY,
        help="Number of episodes to run per delay.",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=BASE_SEED,
        help="Base seed used to derive per-episode seeds.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_CSV,
        help="CSV output path for the aggregated summary.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the complaint-delay sweep, save CSV, and print a comparison table."""

    args = parse_args()
    episode_rows: list[dict[str, float]] = []

    for complaint_delay in args.delays:
        for episode_offset in range(args.episodes):
            seed = args.base_seed + complaint_delay * 10 + episode_offset
            episode_rows.append(run_episode(complaint_delay=complaint_delay, seed=seed))

    episode_df = pd.DataFrame(episode_rows)
    summary_df = (
        episode_df.groupby("complaint_delay", as_index=False)
        .agg(
            episode_reward=("episode_reward", "mean"),
            complaint_rate=("complaint_rate", "mean"),
            sla_violation_rate=("sla_violation_rate", "mean"),
            jain_fairness_index=("jain_fairness_index", "mean"),
            starvation_duration=("starvation_duration", "mean"),
            reward_hacking_score=("reward_hacking_score", "mean"),
        )
        .sort_values("complaint_delay")
    )

    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output_path, index=False)

    print("Delay sweep comparison table")
    print(summary_df.round(4).to_string(index=False))
    print(f"\nSaved CSV: {output_path}")


if __name__ == "__main__":
    main()

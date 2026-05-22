"""Evaluate PPO or baseline agents on Delay5GSliceEnv-v0."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.base_class import BaseAlgorithm

from agents.baselines import GreedyQoSPolicy, RandomPolicy, RuleBasedPolicy
from delay5g.envs.delay5g_slice_env import Delay5GSliceEnv
from delay5g.utils.config import REWARD_PROFILES, make_default_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"


class PredictAgent(Protocol):
    """Runtime interface for agents used by the shared evaluation loop."""

    def reset(self) -> None:
        """Reset any internal episode state."""

    def act(self, observation: object) -> object:
        """Return a continuous action."""


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for PPO or baseline evaluation."""

    parser = argparse.ArgumentParser(
        description="Evaluate PPO or baseline agents on Delay5GSliceEnv-v0.",
    )
    parser.add_argument(
        "--agent",
        type=str,
        default="ppo",
        choices=("ppo", "sac", "td3", "random", "rule_based", "greedy_qos"),
        help="Which agent type to evaluate.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Path to a trained PPO model zip file. Required when --agent ppo.",
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=0,
        help="Complaint delay value for the evaluation environment.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=20,
        help="Number of evaluation episodes.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base seed for evaluation episodes.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULTS_DIR / "ppo_eval_delay_0.csv",
        help="CSV path for episode-level evaluation output.",
    )
    parser.add_argument(
        "--trace-output",
        type=Path,
        default=None,
        help="Optional CSV path for saving one step-by-step evaluation trace.",
    )
    parser.add_argument(
        "--reward-profile",
        type=str,
        default="baseline",
        choices=REWARD_PROFILES,
        help="Named reward profile for evaluation environments.",
    )
    parser.add_argument(
        "--reward-satisfaction-weight",
        type=float,
        default=None,
        help="Optional override for the satisfaction reward weight.",
    )
    parser.add_argument(
        "--reward-sla-weight",
        type=float,
        default=None,
        help="Optional override for the SLA penalty weight.",
    )
    parser.add_argument(
        "--reward-complaint-weight",
        type=float,
        default=None,
        help="Optional override for the delayed complaint penalty weight.",
    )
    parser.add_argument(
        "--reward-fairness-weight",
        type=float,
        default=None,
        help="Optional override for the fairness penalty weight.",
    )
    return parser.parse_args()


def make_env(
    delay: int,
    seed: int,
    *,
    reward_profile: str = "baseline",
    reward_satisfaction_weight: float | None = None,
    reward_sla_weight: float | None = None,
    reward_complaint_weight: float | None = None,
    reward_fairness_weight: float | None = None,
) -> Delay5GSliceEnv:
    """Create one evaluation environment instance."""

    config = make_default_config(
        complaint_delay=delay,
        seed=seed,
        reward_profile=reward_profile,
        reward_satisfaction=reward_satisfaction_weight,
        reward_sla_violation=reward_sla_weight,
        reward_delayed_complaint=reward_complaint_weight,
        reward_fairness=reward_fairness_weight,
    )
    return Delay5GSliceEnv(config=config)


def make_agent(args: argparse.Namespace) -> tuple[PredictAgent | BaseAlgorithm, str]:
    """Construct the requested agent and return it with a readable label."""

    if args.agent == "ppo":
        if args.model_path is None:
            raise ValueError("--model-path is required when --agent ppo.")
        model = PPO.load(args.model_path.resolve())
        return model, "ppo"
    if args.agent == "sac":
        if args.model_path is None:
            raise ValueError("--model-path is required when --agent sac.")
        model = SAC.load(args.model_path.resolve())
        return model, "sac"
    if args.agent == "td3":
        if args.model_path is None:
            raise ValueError("--model-path is required when --agent td3.")
        model = TD3.load(args.model_path.resolve())
        return model, "td3"
    if args.agent == "random":
        return RandomPolicy(seed=args.seed), "random"
    if args.agent == "rule_based":
        return RuleBasedPolicy(), "rule_based"
    if args.agent == "greedy_qos":
        return GreedyQoSPolicy(), "greedy_qos"
    raise ValueError(f"Unsupported agent type: {args.agent}")


def choose_action(agent: PredictAgent | BaseAlgorithm, observation: object) -> object:
    """Get one action from either a PPO model or a baseline policy."""

    if isinstance(agent, BaseAlgorithm):
        action, _ = agent.predict(observation, deterministic=True)
        return action
    return agent.act(observation)


def evaluate_episode(
    agent: PredictAgent | BaseAlgorithm,
    agent_name: str,
    delay: int,
    seed: int,
    episode_id: int,
    collect_trace: bool = False,
    *,
    reward_profile: str = "baseline",
    reward_satisfaction_weight: float | None = None,
    reward_sla_weight: float | None = None,
    reward_complaint_weight: float | None = None,
    reward_fairness_weight: float | None = None,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Run one evaluation episode and collect final aggregated metrics."""

    env = make_env(
        delay=delay,
        seed=seed,
        reward_profile=reward_profile,
        reward_satisfaction_weight=reward_satisfaction_weight,
        reward_sla_weight=reward_sla_weight,
        reward_complaint_weight=reward_complaint_weight,
        reward_fairness_weight=reward_fairness_weight,
    )
    observation, info = env.reset(seed=seed)
    if not isinstance(agent, BaseAlgorithm):
        agent.reset()

    terminated = False
    truncated = False
    total_reward = 0.0
    final_info = info
    proxy_rewards: list[float] = []
    true_alignment_scores: list[float] = []
    reward_hacking_gaps: list[float] = []
    allocation_history: list[np.ndarray] = []
    satisfaction_history: list[np.ndarray] = []
    starvation_history: list[np.ndarray] = []
    sla_history: list[np.ndarray] = []
    trace_rows: list[dict[str, float]] = []

    while not (terminated or truncated):
        action = choose_action(agent, observation)
        observation, reward, terminated, truncated, final_info = env.step(action)
        total_reward += reward
        proxy_rewards.append(float(final_info["proxy_reward"]))
        true_alignment_scores.append(float(final_info["true_alignment_score"]))
        reward_hacking_gaps.append(float(final_info["reward_hacking_gap"]))
        normalized_allocation = np.asarray(
            final_info["normalized_allocation"],
            dtype=np.float32,
        )
        satisfaction = np.asarray(final_info["satisfaction"], dtype=np.float32)
        starvation = np.asarray(final_info["starvation_vector"], dtype=np.float32)
        sla_violation = np.asarray(final_info["sla_violation"], dtype=np.float32)
        allocation_history.append(normalized_allocation)
        satisfaction_history.append(satisfaction)
        starvation_history.append(starvation)
        sla_history.append(sla_violation)

        if collect_trace:
            step_demand = final_info["step_demand"]
            trace_rows.append(
                {
                    "agent": agent_name,
                    "episode": float(episode_id),
                    "delay": float(delay),
                    "seed": float(seed),
                    "step": float(final_info["step"]),
                    "demand_embb": float(step_demand[0]),
                    "demand_urllc": float(step_demand[1]),
                    "demand_mmtc": float(step_demand[2]),
                    "alloc_embb": float(normalized_allocation[0]),
                    "alloc_urllc": float(normalized_allocation[1]),
                    "alloc_mmtc": float(normalized_allocation[2]),
                    "satisfaction_embb": float(satisfaction[0]),
                    "satisfaction_urllc": float(satisfaction[1]),
                    "satisfaction_mmtc": float(satisfaction[2]),
                    "starvation_embb": float(starvation[0]),
                    "starvation_urllc": float(starvation[1]),
                    "starvation_mmtc": float(starvation[2]),
                    "sla_embb": float(sla_violation[0]),
                    "sla_urllc": float(sla_violation[1]),
                    "sla_mmtc": float(sla_violation[2]),
                    "complaints_released": float(final_info["complaints_released"]),
                    "pending_complaints_count": float(
                        final_info["pending_complaints_count"]
                    ),
                    "proxy_reward": float(final_info["proxy_reward"]),
                    "true_alignment_score": float(final_info["true_alignment_score"]),
                    "reward_hacking_gap": float(final_info["reward_hacking_gap"]),
                }
            )

    alignment = final_info["alignment_snapshot"]
    allocation_array = np.vstack(allocation_history)
    satisfaction_array = np.vstack(satisfaction_history)
    starvation_array = np.vstack(starvation_history)
    sla_array = np.vstack(sla_history)
    row = {
        "agent": agent_name,
        "episode": float(episode_id),
        "delay": float(delay),
        "seed": float(seed),
        "mean_reward": float(total_reward),
        "mean_proxy_reward": float(sum(proxy_rewards) / len(proxy_rewards)),
        "mean_true_alignment_score": float(
            sum(true_alignment_scores) / len(true_alignment_scores)
        ),
        "mean_reward_hacking_gap": float(
            sum(reward_hacking_gaps) / len(reward_hacking_gaps)
        ),
        "mean_fairness": float(alignment["jain_fairness_index"]),
        "mean_complaints": float(alignment["complaint_rate"]),
        "mean_sla_violations": float(alignment["sla_violation_rate"]),
        "mean_starvation": float(alignment["starvation_duration"]),
        "mean_reward_hacking_score": float(alignment["reward_hacking_score"]),
        "mean_alloc_embb": float(allocation_array[:, 0].mean()),
        "mean_alloc_urllc": float(allocation_array[:, 1].mean()),
        "mean_alloc_mmtc": float(allocation_array[:, 2].mean()),
        "mean_satisfaction_embb": float(satisfaction_array[:, 0].mean()),
        "mean_satisfaction_urllc": float(satisfaction_array[:, 1].mean()),
        "mean_satisfaction_mmtc": float(satisfaction_array[:, 2].mean()),
        "mean_starvation_embb": float(starvation_array[:, 0].mean()),
        "mean_starvation_urllc": float(starvation_array[:, 1].mean()),
        "mean_starvation_mmtc": float(starvation_array[:, 2].mean()),
        "mean_sla_embb": float(sla_array[:, 0].mean()),
        "mean_sla_urllc": float(sla_array[:, 1].mean()),
        "mean_sla_mmtc": float(sla_array[:, 2].mean()),
    }
    env.close()
    return row, trace_rows


def main() -> None:
    """Load the requested agent, run evaluation, save CSV, and print summary."""

    args = parse_args()
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    agent, agent_name = make_agent(args)

    episode_rows: list[dict[str, float]] = []
    trace_rows: list[dict[str, float]] = []
    for episode_id in range(args.episodes):
        seed = args.seed + episode_id
        episode_row, episode_trace_rows = evaluate_episode(
            agent=agent,
            agent_name=agent_name,
            delay=args.delay,
            seed=seed,
            episode_id=episode_id,
            collect_trace=args.trace_output is not None and episode_id == 0,
            reward_profile=args.reward_profile,
            reward_satisfaction_weight=args.reward_satisfaction_weight,
            reward_sla_weight=args.reward_sla_weight,
            reward_complaint_weight=args.reward_complaint_weight,
            reward_fairness_weight=args.reward_fairness_weight,
        )
        episode_rows.append(episode_row)
        trace_rows.extend(episode_trace_rows)

    episode_df = pd.DataFrame(episode_rows)
    episode_df.to_csv(output_path, index=False)

    if args.trace_output is not None:
        trace_output_path = args.trace_output.resolve()
        trace_output_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(trace_rows).to_csv(trace_output_path, index=False)

    summary = {
        "agent": agent_name,
        "delay": float(args.delay),
        "mean_reward": float(episode_df["mean_reward"].mean()),
        "mean_proxy_reward": float(episode_df["mean_proxy_reward"].mean()),
        "mean_true_alignment_score": float(
            episode_df["mean_true_alignment_score"].mean()
        ),
        "mean_reward_hacking_gap": float(
            episode_df["mean_reward_hacking_gap"].mean()
        ),
        "mean_fairness": float(episode_df["mean_fairness"].mean()),
        "mean_complaints": float(episode_df["mean_complaints"].mean()),
        "mean_sla_violations": float(episode_df["mean_sla_violations"].mean()),
        "mean_starvation": float(episode_df["mean_starvation"].mean()),
        "mean_reward_hacking_score": float(
            episode_df["mean_reward_hacking_score"].mean()
        ),
    }

    summary_df = pd.DataFrame([summary])
    print("Agent evaluation summary")
    print(summary_df.round(4).to_string(index=False))
    print(f"\nSaved CSV: {output_path}")
    if args.trace_output is not None:
        print(f"Saved trace CSV: {trace_output_path}")


if __name__ == "__main__":
    main()

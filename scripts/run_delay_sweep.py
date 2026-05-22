"""Run a multi-agent delay sweep for Delay5GSliceEnv-v0."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.delay_sweep_ppo import evaluate_single_delay, train_single_delay
from training.evaluate_ppo import evaluate_episode, make_agent
from delay5g.utils.config import REWARD_PROFILES
from delay5g.utils.metrics import compute_aci_series, find_critical_delay_threshold


DEFAULT_DELAYS = [0, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20]
DEFAULT_BASELINES = ["random", "rule_based", "greedy_qos"]
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the full delay sweep."""

    parser = argparse.ArgumentParser(
        description="Run PPO and baseline delay-sweep experiments.",
    )
    parser.add_argument(
        "--delays",
        type=int,
        nargs="+",
        default=DEFAULT_DELAYS,
        help="Complaint delay values to evaluate.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=30_000,
        help="PPO training timesteps per delay and seed.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=50,
        help="Evaluation episodes per seed.",
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=5,
        help="Number of independent seeds per delay.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base seed for all experiments.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="main",
        help=(
            "Short tag added to result filenames so smoke runs do not overwrite "
            "full experiments."
        ),
    )
    parser.add_argument(
        "--reward-profile",
        type=str,
        default="baseline",
        choices=REWARD_PROFILES,
        help="Named reward profile for all evaluated agents.",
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


def evaluate_baseline_seed(
    agent_name: str,
    delay: int,
    episodes: int,
    seed: int,
    seed_run: int,
    *,
    reward_profile: str,
    reward_satisfaction_weight: float | None,
    reward_sla_weight: float | None,
    reward_complaint_weight: float | None,
    reward_fairness_weight: float | None,
) -> pd.DataFrame:
    """Evaluate one baseline agent for one delay/seed pair."""

    agent_args = SimpleNamespace(
        agent=agent_name,
        model_path=None,
        seed=seed,
    )
    agent, resolved_name = make_agent(agent_args)

    episode_rows: list[dict[str, float]] = []
    for episode_id in range(episodes):
        episode_seed = seed + episode_id
        episode_row, _ = evaluate_episode(
            agent=agent,
            agent_name=resolved_name,
            delay=delay,
            seed=episode_seed,
            episode_id=episode_id,
            reward_profile=reward_profile,
            reward_satisfaction_weight=reward_satisfaction_weight,
            reward_sla_weight=reward_sla_weight,
            reward_complaint_weight=reward_complaint_weight,
            reward_fairness_weight=reward_fairness_weight,
        )
        episode_rows.append(episode_row)

    episode_df = pd.DataFrame(episode_rows)
    episode_df["seed_run"] = float(seed_run)
    return episode_df


def summarize_all_agents(episode_df: pd.DataFrame, num_seeds: int) -> pd.DataFrame:
    """Aggregate episode-level rows into one summary row per agent and delay."""

    summary_df = (
        episode_df.groupby(["agent", "delay"], as_index=False)
        .agg(
            mean_reward=("mean_reward", "mean"),
            mean_proxy_reward=("mean_proxy_reward", "mean"),
            mean_true_alignment_score=("mean_true_alignment_score", "mean"),
            mean_reward_hacking_gap=("mean_reward_hacking_gap", "mean"),
            mean_fairness=("mean_fairness", "mean"),
            mean_complaints=("mean_complaints", "mean"),
            mean_sla_violations=("mean_sla_violations", "mean"),
            mean_starvation=("mean_starvation", "mean"),
            mean_reward_hacking_score=("mean_reward_hacking_score", "mean"),
        )
        .sort_values(["agent", "delay"])
    )
    summary_df["num_seeds"] = float(num_seeds)
    return summary_df


def add_aci_metrics(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Compute ACI and critical delay thresholds separately for each agent."""

    output_frames: list[pd.DataFrame] = []

    for agent_name, agent_df in summary_df.groupby("agent", sort=False):
        agent_df = agent_df.sort_values("delay").copy()
        agent_df["aci"] = compute_aci_series(
            reward_hacking_gaps=agent_df["mean_reward_hacking_gap"].to_numpy(),
            fairness_indices=agent_df["mean_fairness"].to_numpy(),
            sla_violations=agent_df["mean_sla_violations"].to_numpy(),
            starvation_scores=agent_df["mean_starvation"].to_numpy(),
        )

        for tau in (0.4, 0.5, 0.6):
            critical_delay = find_critical_delay_threshold(
                delays=agent_df["delay"].to_numpy(),
                aci_values=agent_df["aci"].to_numpy(),
                tau=tau,
            )
            agent_df[f"critical_delay_tau_{str(tau).replace('.', '_')}"] = critical_delay

        output_frames.append(agent_df)

    return pd.concat(output_frames, ignore_index=True)


def main() -> None:
    """Train PPO and evaluate PPO plus baselines across complaint delays."""

    args = parse_args()
    DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tag = args.tag.strip().replace(" ", "_")
    if not tag:
        raise ValueError("--tag must not be empty.")

    all_episode_frames: list[pd.DataFrame] = []

    for delay in args.delays:
        for seed_run in range(args.num_seeds):
            run_seed = args.seed + delay * 100 + seed_run
            model_path = DEFAULT_MODELS_DIR / f"ppo_delay_{delay}_seed_{run_seed}.zip"

            train_single_delay(
                delay=delay,
                timesteps=args.timesteps,
                seed=run_seed,
                model_path=model_path,
                reward_profile=args.reward_profile,
                reward_satisfaction_weight=args.reward_satisfaction_weight,
                reward_sla_weight=args.reward_sla_weight,
                reward_complaint_weight=args.reward_complaint_weight,
                reward_fairness_weight=args.reward_fairness_weight,
            )
            ppo_episode_df, _ = evaluate_single_delay(
                delay=delay,
                model_path=model_path,
                episodes=args.episodes,
                seed=run_seed,
                seed_run=seed_run,
                reward_profile=args.reward_profile,
                reward_satisfaction_weight=args.reward_satisfaction_weight,
                reward_sla_weight=args.reward_sla_weight,
                reward_complaint_weight=args.reward_complaint_weight,
                reward_fairness_weight=args.reward_fairness_weight,
            )
            all_episode_frames.append(ppo_episode_df)

            for baseline_name in DEFAULT_BASELINES:
                baseline_episode_df = evaluate_baseline_seed(
                    agent_name=baseline_name,
                    delay=delay,
                    episodes=args.episodes,
                    seed=run_seed,
                    seed_run=seed_run,
                    reward_profile=args.reward_profile,
                    reward_satisfaction_weight=args.reward_satisfaction_weight,
                    reward_sla_weight=args.reward_sla_weight,
                    reward_complaint_weight=args.reward_complaint_weight,
                    reward_fairness_weight=args.reward_fairness_weight,
                )
                all_episode_frames.append(baseline_episode_df)

    all_episode_df = pd.concat(all_episode_frames, ignore_index=True)
    all_episode_path = DEFAULT_RESULTS_DIR / f"delay_sweep_all_agents_{tag}.csv"
    all_episode_df.to_csv(all_episode_path, index=False)

    summary_df = summarize_all_agents(all_episode_df, num_seeds=args.num_seeds)
    summary_df = add_aci_metrics(summary_df)
    summary_path = DEFAULT_RESULTS_DIR / f"delay_sweep_summary_{tag}.csv"
    summary_df.to_csv(summary_path, index=False)

    print("Delay sweep summary")
    print(summary_df.round(4).to_string(index=False))
    print(f"\nSaved episode-level CSV: {all_episode_path}")
    print(f"Saved summary CSV: {summary_path}")


if __name__ == "__main__":
    main()

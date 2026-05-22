"""Run multi-algorithm delay-sweep experiments in fresh stage folders."""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.noise import NormalActionNoise

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from delay5g.utils.config import REWARD_PROFILES
from delay5g.utils.metrics import compute_aci_series
from training.evaluate_ppo import evaluate_episode, make_agent
from training.train_ppo import make_env


MPL_CONFIG_DIR = PROJECT_ROOT / ".mplconfig"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))
DEFAULT_DELAYS = [0, 2, 5, 8, 10, 14, 20]
DEFAULT_ALGORITHMS = ["ppo", "sac", "td3", "random", "rule_based", "greedy_qos"]
LEARNED_ALGOS = {"ppo", "sac", "td3"}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the multi-algorithm stage runner."""

    parser = argparse.ArgumentParser(
        description="Run non-destructive multi-algorithm delay sweeps.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="multi_algorithm_stage",
        help="Short label used in output folder names.",
    )
    parser.add_argument(
        "--algorithms",
        type=str,
        nargs="+",
        default=DEFAULT_ALGORITHMS,
        help="Algorithms/policies to evaluate.",
    )
    parser.add_argument(
        "--delays",
        type=int,
        nargs="+",
        default=DEFAULT_DELAYS,
        help="Complaint delays for the sweep.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=30_000,
        help="Training timesteps per learned algorithm/delay.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=50,
        help="Evaluation episodes per trained model or heuristic seed.",
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=5,
        help="Number of train/eval seeds per delay.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base seed for all runs.",
    )
    parser.add_argument(
        "--reward-profile",
        type=str,
        default="baseline",
        choices=REWARD_PROFILES,
        help="Reward profile passed into every environment.",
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
    parser.add_argument(
        "--run-preflight",
        action="store_true",
        help="Run sanity checks, unit tests, and one short PPO smoke test first.",
    )
    parser.add_argument(
        "--base-results-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "stage_runs",
        help="Parent directory for stage-specific result folders.",
    )
    parser.add_argument(
        "--base-models-dir",
        type=Path,
        default=PROJECT_ROOT / "models" / "stage_runs",
        help="Parent directory for stage-specific model folders.",
    )
    return parser.parse_args()


def run_command(command: list[str], *, label: str) -> None:
    """Run one subprocess command and stop on failure."""

    print(f"\n[{label}]", flush=True)
    print(" ".join(command), flush=True)
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))
    completed = subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=False)
    if completed.returncode != 0:
        raise SystemExit(
            f"{label} failed with exit code {completed.returncode}. "
            "No further multi-algorithm commands were run."
        )


def build_stage_paths(tag: str, base_results_dir: Path, base_models_dir: Path) -> tuple[Path, Path]:
    """Create timestamped output directories for one multi-algorithm stage run."""

    safe_tag = tag.strip().replace(" ", "_")
    if not safe_tag:
        raise ValueError("--tag must not be empty.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{safe_tag}_{timestamp}"
    results_dir = base_results_dir.resolve() / run_name
    models_dir = base_models_dir.resolve() / run_name
    results_dir.mkdir(parents=True, exist_ok=False)
    models_dir.mkdir(parents=True, exist_ok=False)
    return results_dir, models_dir


def run_preflight_checks() -> None:
    """Run the required stability checks before larger experiments."""

    python = sys.executable
    run_command([python, "scripts/sanity_check_env.py"], label="sanity_check_env.py")
    run_command([python, "-m", "pytest", "tests/test_env_basic.py", "-q"], label="tests/test_env_basic.py")
    run_command(
        [
            python,
            "-m",
            "training.train_ppo",
            "--delay",
            "10",
            "--timesteps",
            "1000",
            "--seed",
            "42",
            "--model-path",
            "/tmp/delay5g_multi_algo_smoke.zip",
            "--learning-rate",
            "0.0001",
            "--n-steps",
            "256",
            "--batch-size",
            "64",
            "--gamma",
            "0.99",
            "--gae-lambda",
            "0.95",
            "--ent-coef",
            "0.01",
            "--verbose",
            "0",
            "--reward-profile",
            "baseline",
        ],
        label="ppo_smoke_test",
    )


def train_learned_algorithm(
    algorithm: str,
    delay: int,
    timesteps: int,
    seed: int,
    model_path: Path,
    *,
    reward_profile: str,
    reward_satisfaction_weight: float | None,
    reward_sla_weight: float | None,
    reward_complaint_weight: float | None,
    reward_fairness_weight: float | None,
) -> None:
    """Train one SB3 algorithm for one delay/seed and save the model."""

    env = make_env(
        delay=delay,
        seed=seed,
        reward_profile=reward_profile,
        reward_satisfaction_weight=reward_satisfaction_weight,
        reward_sla_weight=reward_sla_weight,
        reward_complaint_weight=reward_complaint_weight,
        reward_fairness_weight=reward_fairness_weight,
    )

    if algorithm == "ppo":
        model = PPO(
            policy="MlpPolicy",
            env=env,
            seed=seed,
            learning_rate=1e-4,
            n_steps=512,
            batch_size=64,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.01,
            verbose=0,
        )
    elif algorithm == "sac":
        model = SAC(
            policy="MlpPolicy",
            env=env,
            seed=seed,
            learning_rate=3e-4,
            buffer_size=50_000,
            batch_size=128,
            gamma=0.99,
            train_freq=1,
            gradient_steps=1,
            learning_starts=1_000,
            verbose=0,
        )
    elif algorithm == "td3":
        action_noise = NormalActionNoise(
            mean=np.zeros(3, dtype=np.float32),
            sigma=0.1 * np.ones(3, dtype=np.float32),
        )
        model = TD3(
            policy="MlpPolicy",
            env=env,
            seed=seed,
            learning_rate=3e-4,
            buffer_size=50_000,
            batch_size=128,
            gamma=0.99,
            train_freq=1,
            gradient_steps=1,
            learning_starts=1_000,
            action_noise=action_noise,
            verbose=0,
        )
    else:
        raise ValueError(f"Unsupported learned algorithm: {algorithm}")

    model.learn(total_timesteps=timesteps)
    model.save(model_path)
    env.close()


def evaluate_agent_seed(
    algorithm: str,
    delay: int,
    episodes: int,
    seed: int,
    seed_run: int,
    model_path: Path | None,
    *,
    reward_profile: str,
    reward_satisfaction_weight: float | None,
    reward_sla_weight: float | None,
    reward_complaint_weight: float | None,
    reward_fairness_weight: float | None,
) -> tuple[pd.DataFrame, dict[str, float | str]]:
    """Evaluate one algorithm for one delay/seed pair."""

    agent_args = SimpleNamespace(
        agent=algorithm,
        model_path=model_path,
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
    summary = {
        "agent": resolved_name,
        "delay": float(delay),
        "seed_run": float(seed_run),
        "seed": float(seed),
        "evaluation_episodes": float(episodes),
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
        "mean_alloc_embb": float(episode_df["mean_alloc_embb"].mean()),
        "mean_alloc_urllc": float(episode_df["mean_alloc_urllc"].mean()),
        "mean_alloc_mmtc": float(episode_df["mean_alloc_mmtc"].mean()),
    }
    return episode_df, summary


def mean_std_ci95(series: pd.Series) -> tuple[float, float, float]:
    """Return mean, sample std, and 95% CI half-width for one series."""

    values = series.astype(float)
    mean = float(values.mean())
    if len(values) <= 1:
        return mean, 0.0, 0.0
    std = float(values.std(ddof=1))
    ci95 = float(1.96 * std / math.sqrt(len(values)))
    return mean, std, ci95


def add_seed_level_aci(seed_df: pd.DataFrame) -> pd.DataFrame:
    """Compute ACI separately for each agent/seed series across delays."""

    output_frames: list[pd.DataFrame] = []
    for (agent, seed_run), run_df in seed_df.groupby(["agent", "seed_run"], sort=False):
        run_df = run_df.sort_values("delay").copy()
        run_df["aci"] = compute_aci_series(
            reward_hacking_gaps=run_df["mean_reward_hacking_gap"].to_numpy(),
            fairness_indices=run_df["mean_fairness"].to_numpy(),
            sla_violations=run_df["mean_sla_violations"].to_numpy(),
            starvation_scores=run_df["mean_starvation"].to_numpy(),
        )
        output_frames.append(run_df)
    return pd.concat(output_frames, ignore_index=True)


def build_summary(seed_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate one row per algorithm/delay with mean/std/CI across seeds."""

    metric_names = [
        "mean_reward",
        "mean_proxy_reward",
        "mean_true_alignment_score",
        "mean_reward_hacking_gap",
        "mean_fairness",
        "mean_complaints",
        "mean_sla_violations",
        "mean_starvation",
        "mean_reward_hacking_score",
        "aci",
        "mean_alloc_embb",
        "mean_alloc_urllc",
        "mean_alloc_mmtc",
    ]

    rows: list[dict[str, float | str]] = []
    for (agent, delay), group_df in seed_df.groupby(["agent", "delay"], sort=True):
        row: dict[str, float | str] = {
            "agent": str(agent),
            "delay": float(delay),
            "num_seeds": float(len(group_df)),
            "evaluation_episodes": float(group_df["evaluation_episodes"].iloc[0]),
        }
        for metric in metric_names:
            mean, std, ci95 = mean_std_ci95(group_df[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_ci95"] = ci95
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["agent", "delay"]).reset_index(drop=True)


def main() -> None:
    """Run the multi-algorithm comparison stage."""

    args = parse_args()
    results_dir, models_dir = build_stage_paths(
        tag=args.tag,
        base_results_dir=args.base_results_dir,
        base_models_dir=args.base_models_dir,
    )

    print("Created multi-algorithm stage directories")
    print(f"- results: {results_dir}")
    print(f"- models:  {models_dir}")

    if args.run_preflight:
        run_preflight_checks()

    algorithms = [name.strip() for name in args.algorithms if name.strip()]
    if not algorithms:
        raise ValueError("--algorithms must include at least one entry.")

    all_episode_frames: list[pd.DataFrame] = []
    seed_rows: list[dict[str, float | str]] = []

    for algorithm in algorithms:
        for delay in args.delays:
            for seed_run in range(args.num_seeds):
                run_seed = args.seed + delay * 100 + seed_run
                model_path: Path | None = None
                if algorithm in LEARNED_ALGOS:
                    algo_models_dir = models_dir / algorithm
                    algo_models_dir.mkdir(parents=True, exist_ok=True)
                    model_path = algo_models_dir / f"{algorithm}_delay_{delay}_seed_{run_seed}.zip"
                    train_learned_algorithm(
                        algorithm=algorithm,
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

                episode_df, seed_summary = evaluate_agent_seed(
                    algorithm=algorithm,
                    delay=delay,
                    episodes=args.episodes,
                    seed=run_seed,
                    seed_run=seed_run,
                    model_path=model_path,
                    reward_profile=args.reward_profile,
                    reward_satisfaction_weight=args.reward_satisfaction_weight,
                    reward_sla_weight=args.reward_sla_weight,
                    reward_complaint_weight=args.reward_complaint_weight,
                    reward_fairness_weight=args.reward_fairness_weight,
                )
                all_episode_frames.append(episode_df)
                seed_rows.append(seed_summary)

    all_episode_df = pd.concat(all_episode_frames, ignore_index=True)
    seed_df = pd.DataFrame(seed_rows).sort_values(["agent", "seed_run", "delay"])
    seed_df = add_seed_level_aci(seed_df)
    summary_df = build_summary(seed_df)

    all_episode_path = results_dir / "final_multi_algorithm_results.csv"
    seed_path = results_dir / "final_multi_algorithm_seed_results.csv"
    summary_path = results_dir / "final_multi_algorithm_summary.csv"
    all_episode_df.to_csv(all_episode_path, index=False)
    seed_df.to_csv(seed_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    python = sys.executable
    plot_command = [
        python,
        "scripts/plot_multi_algorithm_results.py",
        "--summary-csv",
        str(summary_path),
        "--output-dir",
        str(results_dir / "final_plots"),
        "--error-bar",
        "ci95",
    ]
    run_command(plot_command, label="multi_algorithm_plot_generation")

    stats_command = [
        python,
        "scripts/run_statistical_tests.py",
        "--seed-results-csv",
        str(seed_path),
        "--output-csv",
        str(results_dir / "final_statistical_tests.csv"),
    ]
    run_command(stats_command, label="multi_algorithm_statistical_tests")

    print("\nMulti-algorithm stage completed successfully")
    print(f"- results directory: {results_dir}")
    print(f"- models directory:  {models_dir}")
    print(f"- episode-level results: {all_episode_path}")
    print(f"- seed-level results: {seed_path}")
    print(f"- summary: {summary_path}")


if __name__ == "__main__":
    main()

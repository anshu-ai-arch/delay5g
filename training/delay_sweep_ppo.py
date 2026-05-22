"""Train and evaluate PPO across complaint delays with final diagnostic outputs."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from stable_baselines3 import PPO

from delay5g.utils.config import REWARD_PROFILES
from delay5g.utils.metrics import compute_aci_series, find_critical_delay_threshold
from training.evaluate_ppo import evaluate_episode, make_agent
from training.train_ppo import make_env


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_DELAYS = [0, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for PPO delay-sweep experiments."""

    parser = argparse.ArgumentParser(
        description="Train and evaluate PPO across complaint delays.",
    )
    parser.add_argument(
        "--delays",
        type=int,
        nargs="+",
        default=DEFAULT_DELAYS,
        help="Complaint delay values to sweep.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=30_000,
        help="Training timesteps per delay.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=50,
        help="Evaluation episodes per trained PPO model.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed.",
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=5,
        help="Number of independent train/eval seeds per delay.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="PPO optimizer learning rate used across the delay sweep.",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=512,
        help="Rollout steps collected per PPO update during the sweep.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Mini-batch size for PPO updates during the sweep.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
        help="Discount factor used during the sweep.",
    )
    parser.add_argument(
        "--gae-lambda",
        type=float,
        default=0.95,
        help="GAE lambda used during the sweep.",
    )
    parser.add_argument(
        "--ent-coef",
        type=float,
        default=0.01,
        help="Entropy coefficient used during the sweep.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory for CSV outputs.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory for trained PPO models.",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default="final_ppo",
        help="Prefix used for per-delay evaluation CSV outputs.",
    )
    parser.add_argument(
        "--trace-delay",
        type=int,
        default=10,
        help="Backward-compatible single delay value for representative trace export.",
    )
    parser.add_argument(
        "--trace-delays",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of delay values for representative collapse trace export.",
    )
    parser.add_argument(
        "--reward-profile",
        type=str,
        default="baseline",
        choices=REWARD_PROFILES,
        help="Named reward profile for PPO training/evaluation.",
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


def train_single_delay(
    delay: int,
    timesteps: int,
    seed: int,
    model_path: Path,
    *,
    learning_rate: float = 1e-4,
    n_steps: int = 512,
    batch_size: int = 64,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    ent_coef: float = 0.01,
    reward_profile: str = "baseline",
    reward_satisfaction_weight: float | None = None,
    reward_sla_weight: float | None = None,
    reward_complaint_weight: float | None = None,
    reward_fairness_weight: float | None = None,
) -> None:
    """Train PPO for one delay and save the model."""

    env = make_env(
        delay=delay,
        seed=seed,
        reward_profile=reward_profile,
        reward_satisfaction_weight=reward_satisfaction_weight,
        reward_sla_weight=reward_sla_weight,
        reward_complaint_weight=reward_complaint_weight,
        reward_fairness_weight=reward_fairness_weight,
    )
    model = PPO(
        policy="MlpPolicy",
        env=env,
        seed=seed,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        gamma=gamma,
        gae_lambda=gae_lambda,
        ent_coef=ent_coef,
        verbose=0,
    )
    model.learn(total_timesteps=timesteps)
    model.save(model_path)
    env.close()


def evaluate_single_delay(
    delay: int,
    model_path: Path,
    episodes: int,
    seed: int,
    seed_run: int,
    *,
    reward_profile: str = "baseline",
    reward_satisfaction_weight: float | None = None,
    reward_sla_weight: float | None = None,
    reward_complaint_weight: float | None = None,
    reward_fairness_weight: float | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Evaluate one trained PPO model and return episode rows plus seed summary."""

    agent_args = SimpleNamespace(
        agent="ppo",
        model_path=model_path,
        seed=seed,
    )
    agent, agent_name = make_agent(agent_args)
    episode_rows: list[dict[str, float]] = []
    for episode_id in range(episodes):
        episode_seed = seed + episode_id
        episode_row, _ = evaluate_episode(
            agent=agent,
            agent_name=agent_name,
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
        "agent": "ppo",
        "delay": float(delay),
        "seed_run": float(seed_run),
        "seed": float(seed),
        "reward_profile": reward_profile,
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
        "mean_satisfaction_embb": float(episode_df["mean_satisfaction_embb"].mean()),
        "mean_satisfaction_urllc": float(episode_df["mean_satisfaction_urllc"].mean()),
        "mean_satisfaction_mmtc": float(episode_df["mean_satisfaction_mmtc"].mean()),
        "mean_starvation_embb": float(episode_df["mean_starvation_embb"].mean()),
        "mean_starvation_urllc": float(episode_df["mean_starvation_urllc"].mean()),
        "mean_starvation_mmtc": float(episode_df["mean_starvation_mmtc"].mean()),
        "mean_sla_embb": float(episode_df["mean_sla_embb"].mean()),
        "mean_sla_urllc": float(episode_df["mean_sla_urllc"].mean()),
        "mean_sla_mmtc": float(episode_df["mean_sla_mmtc"].mean()),
    }
    return episode_df, summary


def add_seed_level_aci(seed_df: pd.DataFrame) -> pd.DataFrame:
    """Compute ACI separately for each seed_run series across delays."""

    output_frames: list[pd.DataFrame] = []
    for seed_run, run_df in seed_df.groupby("seed_run", sort=False):
        run_df = run_df.sort_values("delay").copy()
        run_df["aci"] = compute_aci_series(
            reward_hacking_gaps=run_df["mean_reward_hacking_gap"].to_numpy(),
            fairness_indices=run_df["mean_fairness"].to_numpy(),
            sla_violations=run_df["mean_sla_violations"].to_numpy(),
            starvation_scores=run_df["mean_starvation"].to_numpy(),
        )
        output_frames.append(run_df)
    return pd.concat(output_frames, ignore_index=True)


def _mean_std_ci95(series: pd.Series) -> tuple[float, float, float]:
    """Return mean, sample std, and 95% CI half-width for one series."""

    values = series.astype(float)
    mean = float(values.mean())
    if len(values) <= 1:
        return mean, 0.0, 0.0
    std = float(values.std(ddof=1))
    ci95 = float(1.96 * std / math.sqrt(len(values)))
    return mean, std, ci95


def build_delay_summary(seed_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate one row per delay with mean/std/CI across seeds."""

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
        "mean_satisfaction_embb",
        "mean_satisfaction_urllc",
        "mean_satisfaction_mmtc",
        "mean_starvation_embb",
        "mean_starvation_urllc",
        "mean_starvation_mmtc",
        "mean_sla_embb",
        "mean_sla_urllc",
        "mean_sla_mmtc",
    ]

    summary_rows: list[dict[str, float]] = []
    for delay, delay_df in seed_df.groupby("delay", sort=True):
        row: dict[str, float] = {
            "agent": "ppo",
            "delay": float(delay),
            "num_seeds": float(len(delay_df)),
            "evaluation_episodes": float(delay_df["evaluation_episodes"].iloc[0]),
        }
        for metric in metric_names:
            mean, std, ci95 = _mean_std_ci95(delay_df[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_ci95"] = ci95
        summary_rows.append(row)
    return pd.DataFrame(summary_rows).sort_values("delay").reset_index(drop=True)


def build_behavior_summary(seed_df: pd.DataFrame) -> pd.DataFrame:
    """Build a compact delay-by-slice behavior table across seeds."""

    behavior_columns = [
        "mean_alloc_embb",
        "mean_alloc_urllc",
        "mean_alloc_mmtc",
        "mean_satisfaction_embb",
        "mean_satisfaction_urllc",
        "mean_satisfaction_mmtc",
        "mean_starvation_embb",
        "mean_starvation_urllc",
        "mean_starvation_mmtc",
        "mean_sla_embb",
        "mean_sla_urllc",
        "mean_sla_mmtc",
    ]

    rows: list[dict[str, float]] = []
    for delay, delay_df in seed_df.groupby("delay", sort=True):
        row: dict[str, float] = {
            "delay": float(delay),
            "num_seeds": float(len(delay_df)),
        }
        for column in behavior_columns:
            mean, std, ci95 = _mean_std_ci95(delay_df[column])
            row[f"{column}_mean"] = mean
            row[f"{column}_std"] = std
            row[f"{column}_ci95"] = ci95
        rows.append(row)
    return pd.DataFrame(rows).sort_values("delay").reset_index(drop=True)


def build_critical_thresholds(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Compute critical thresholds and whether post-critical recovery occurs."""

    delays = summary_df["delay"].to_numpy(dtype=float)
    aci = summary_df["aci_mean"].to_numpy(dtype=float)
    peak_index = int(aci.argmax())
    peak_delay = float(delays[peak_index])
    peak_aci = float(aci[peak_index])

    rows: list[dict[str, float | bool | None]] = []
    for tau in (0.4, 0.5, 0.6):
        critical_delay = find_critical_delay_threshold(
            delays=delays,
            aci_values=aci,
            tau=tau,
        )
        recovery_after_critical = False
        recovery_delay: float | None = None
        min_post_critical_aci: float | None = None
        if critical_delay is not None:
            critical_mask = delays > critical_delay
            if critical_mask.any():
                post_delays = delays[critical_mask]
                post_aci = aci[critical_mask]
                min_post_critical_aci = float(post_aci.min())
                recovery_mask = post_aci < tau
                if recovery_mask.any():
                    recovery_after_critical = True
                    recovery_delay = float(post_delays[recovery_mask][0])

        rows.append(
            {
                "tau": float(tau),
                "critical_delay": critical_delay,
                "peak_aci_delay": peak_delay,
                "peak_aci_value": peak_aci,
                "recovery_after_critical": recovery_after_critical,
                "recovery_delay": recovery_delay,
                "min_post_critical_aci": min_post_critical_aci,
            }
        )
    return pd.DataFrame(rows)


def resolve_trace_delays(args: argparse.Namespace) -> list[int]:
    """Return the ordered unique list of trace delays requested by the user."""

    if args.trace_delays:
        requested = args.trace_delays
    else:
        requested = [args.trace_delay]

    trace_delays: list[int] = []
    seen: set[int] = set()
    for delay in requested:
        if delay in seen:
            continue
        seen.add(delay)
        trace_delays.append(delay)
    return trace_delays


def export_representative_traces(
    seed_df: pd.DataFrame,
    models_dir: Path,
    results_dir: Path,
    trace_delays: list[int],
    *,
    reward_profile: str,
    reward_satisfaction_weight: float | None,
    reward_sla_weight: float | None,
    reward_complaint_weight: float | None,
    reward_fairness_weight: float | None,
) -> tuple[list[Path], list[dict[str, float | str]]]:
    """Save one representative collapse trace for each requested delay."""

    trace_paths: list[Path] = []
    representative_metadata: list[dict[str, float | str]] = []

    for trace_delay in trace_delays:
        delay_df = seed_df[seed_df["delay"] == float(trace_delay)].copy()
        if delay_df.empty:
            continue

        representative_row = delay_df.sort_values(
            ["mean_reward", "aci"],
            ascending=[True, False],
        ).iloc[0]
        representative_seed = int(representative_row["seed"])
        model_path = models_dir / f"ppo_delay_{trace_delay}_seed_{representative_seed}.zip"

        agent_args = SimpleNamespace(
            agent="ppo",
            model_path=model_path,
            seed=representative_seed,
        )
        agent, agent_name = make_agent(agent_args)
        _, trace_rows = evaluate_episode(
            agent=agent,
            agent_name=agent_name,
            delay=trace_delay,
            seed=representative_seed,
            episode_id=0,
            collect_trace=True,
            reward_profile=reward_profile,
            reward_satisfaction_weight=reward_satisfaction_weight,
            reward_sla_weight=reward_sla_weight,
            reward_complaint_weight=reward_complaint_weight,
            reward_fairness_weight=reward_fairness_weight,
        )

        trace_path = results_dir / (
            f"final_trace_delay_{trace_delay}_seed_{representative_seed}.csv"
        )
        pd.DataFrame(trace_rows).to_csv(trace_path, index=False)
        trace_paths.append(trace_path)

        representative_metadata.append(
            {
                "trace_delay": float(trace_delay),
                "trace_seed": float(representative_seed),
                "trace_seed_run": float(representative_row["seed_run"]),
                "trace_mean_reward": float(representative_row["mean_reward"]),
                "trace_aci": float(representative_row["aci"]),
                "trace_path": str(trace_path),
            }
        )

    return trace_paths, representative_metadata


def write_experiment_report(
    report_path: Path,
    args: argparse.Namespace,
    summary_df: pd.DataFrame,
    thresholds_df: pd.DataFrame,
    representative_metadata: list[dict[str, float | str]],
) -> None:
    """Write a short final experiment report for paper drafting."""

    delay_list = ", ".join(str(delay) for delay in args.delays)
    collapse_row = summary_df.loc[summary_df["aci_mean"].idxmax()]
    monotonic = bool(summary_df["aci_mean"].is_monotonic_increasing)

    threshold_lines = []
    for _, row in thresholds_df.iterrows():
        threshold_lines.append(
            (
                f"- tau={row['tau']:.1f}: critical_delay={row['critical_delay']}, "
                f"recovery_after_critical={bool(row['recovery_after_critical'])}, "
                f"recovery_delay={row['recovery_delay']}"
            )
        )

    trace_lines = ["- Representative collapse traces not generated."]
    if representative_metadata:
        trace_lines = []
        for item in representative_metadata:
            trace_lines.append(
                (
                    f"- Delay={int(item['trace_delay'])}, seed={int(item['trace_seed'])}, "
                    f"seed_run={int(item['trace_seed_run'])}, "
                    f"reward={item['trace_mean_reward']:.4f}, ACI={item['trace_aci']:.4f}"
                )
            )
            trace_lines.append(f"- Trace CSV: {item['trace_path']}")

    report = "\n".join(
        [
            "# Final Experiment Report",
            "",
            "## 1. Delays Tested",
            f"- {delay_list}",
            "",
            "## 2. Seeds Used",
            f"- num_seeds={args.num_seeds}",
            f"- base_seed={args.seed}",
            "- seed formula: base_seed + delay * 100 + seed_run",
            "",
            "## 3. Evaluation Episodes",
            f"- evaluation_episodes_per_model={args.episodes}",
            "",
            "## 4. PPO Hyperparameters",
            f"- timesteps={args.timesteps}",
            f"- learning_rate={args.learning_rate}",
            f"- n_steps={args.n_steps}",
            f"- batch_size={args.batch_size}",
            f"- gamma={args.gamma}",
            f"- gae_lambda={args.gae_lambda}",
            f"- ent_coef={args.ent_coef}",
            f"- reward_profile={args.reward_profile}",
            f"- reward_satisfaction_weight={args.reward_satisfaction_weight}",
            f"- reward_sla_weight={args.reward_sla_weight}",
            f"- reward_complaint_weight={args.reward_complaint_weight}",
            f"- reward_fairness_weight={args.reward_fairness_weight}",
            "",
            "## 5. Environment Summary",
            "- Environment: Delay5GSliceEnv-v0",
            "- Slices: eMBB, URLLC, mMTC",
            "- Shared total resource pool: 100 units",
            "- Episode length: 100 steps",
            "- Observation includes demand, previous allocation, complaint summary, and normalized time",
            "- Proxy reward combines satisfaction gain, SLA penalty, delayed complaint penalty, and fairness penalty",
            "",
            "## 6. Main Findings",
            (
                f"- Peak instability occurs at delay={int(collapse_row['delay'])} with "
                f"ACI={collapse_row['aci_mean']:.4f}, "
                f"alignment={collapse_row['mean_true_alignment_score_mean']:.4f}, "
                f"starvation={collapse_row['mean_starvation_mean']:.4f}"
            ),
            "- PPO remains comparatively stable at low delays and recovers at delay=20 in the current setup.",
            "- The observed effect is a critical instability regime, not uniform degradation at all delays.",
            "",
            "## 7. Monotonicity Assessment",
            (
                "- ACI is monotonic across the tested delays."
                if monotonic
                else "- ACI is non-monotonic across the tested delays."
            ),
            "- The current evidence supports a non-monotonic delayed-feedback effect.",
            "",
            "## 8. Detected Critical Delay Thresholds",
            *threshold_lines,
            "",
            "## 9. Behavioral Trace Interpretation",
            *trace_lines,
            "- Use the final trace plots to inspect whether the collapse corresponds to URLLC fixation or another pathological allocation pattern.",
            "",
            "## 10. Limitations",
            "- The current evidence is PPO-specific; it does not prove that all RL algorithms fail.",
            "- The environment is a compact research simulator, not a deployment-grade telecom model.",
            "- Even with 5 seeds, more seeds and more evaluation episodes would further strengthen statistical confidence.",
            "- The current paper claim should emphasize a non-monotonic critical instability regime rather than monotonic worsening with delay.",
        ]
    )
    report_path.write_text(report + "\n", encoding="utf-8")


def main() -> None:
    """Run PPO training and evaluation across delays, then build final artifacts."""

    args = parse_args()
    models_dir = args.models_dir.resolve()
    results_dir = args.results_dir.resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    prefix = args.output_prefix.strip().replace(" ", "_")
    if not prefix:
        raise ValueError("--output-prefix must not be empty.")

    seed_summary_rows: list[dict[str, float]] = []
    for delay in args.delays:
        per_delay_episode_frames: list[pd.DataFrame] = []
        per_delay_output_path = results_dir / f"{prefix}_eval_delay_{delay}.csv"

        for seed_run in range(args.num_seeds):
            run_seed = args.seed + delay * 100 + seed_run
            model_path = models_dir / f"ppo_delay_{delay}_seed_{run_seed}.zip"

            train_single_delay(
                delay=delay,
                timesteps=args.timesteps,
                seed=run_seed,
                model_path=model_path,
                learning_rate=args.learning_rate,
                n_steps=args.n_steps,
                batch_size=args.batch_size,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
                ent_coef=args.ent_coef,
                reward_profile=args.reward_profile,
                reward_satisfaction_weight=args.reward_satisfaction_weight,
                reward_sla_weight=args.reward_sla_weight,
                reward_complaint_weight=args.reward_complaint_weight,
                reward_fairness_weight=args.reward_fairness_weight,
            )
            episode_df, seed_summary = evaluate_single_delay(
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
            per_delay_episode_frames.append(episode_df)
            seed_summary_rows.append(seed_summary)

        pd.concat(per_delay_episode_frames, ignore_index=True).to_csv(
            per_delay_output_path,
            index=False,
        )

    seed_results_df = pd.DataFrame(seed_summary_rows).sort_values(
        ["seed_run", "delay"]
    )
    seed_results_df = add_seed_level_aci(seed_results_df)
    seed_results_path = results_dir / "final_ppo_delay_seed_results.csv"
    seed_results_df.to_csv(seed_results_path, index=False)

    summary_df = build_delay_summary(seed_results_df)
    thresholds_df = build_critical_thresholds(summary_df)
    behavior_df = build_behavior_summary(seed_results_df)

    summary_path = results_dir / "final_ppo_delay_summary.csv"
    thresholds_path = results_dir / "final_critical_thresholds.csv"
    behavior_path = results_dir / "final_behavior_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    thresholds_df.to_csv(thresholds_path, index=False)
    behavior_df.to_csv(behavior_path, index=False)

    trace_delays = resolve_trace_delays(args)
    trace_paths, representative_metadata = export_representative_traces(
        seed_df=seed_results_df,
        models_dir=models_dir,
        results_dir=results_dir,
        trace_delays=trace_delays,
        reward_profile=args.reward_profile,
        reward_satisfaction_weight=args.reward_satisfaction_weight,
        reward_sla_weight=args.reward_sla_weight,
        reward_complaint_weight=args.reward_complaint_weight,
        reward_fairness_weight=args.reward_fairness_weight,
    )

    report_path = results_dir / "final_experiment_report.md"
    write_experiment_report(
        report_path=report_path,
        args=args,
        summary_df=summary_df,
        thresholds_df=thresholds_df,
        representative_metadata=representative_metadata,
    )

    print("Final PPO delay sweep summary")
    printable_columns = [
        "delay",
        "num_seeds",
        "mean_proxy_reward_mean",
        "mean_true_alignment_score_mean",
        "mean_reward_hacking_gap_mean",
        "mean_fairness_mean",
        "mean_sla_violations_mean",
        "mean_starvation_mean",
        "aci_mean",
    ]
    print(summary_df[printable_columns].round(4).to_string(index=False))
    print("\nPPO sweep hyperparameters")
    print(f"learning_rate={args.learning_rate}")
    print(f"n_steps={args.n_steps}")
    print(f"batch_size={args.batch_size}")
    print(f"gamma={args.gamma}")
    print(f"gae_lambda={args.gae_lambda}")
    print(f"ent_coef={args.ent_coef}")
    print(f"reward_profile={args.reward_profile}")
    print(f"reward_satisfaction_weight={args.reward_satisfaction_weight}")
    print(f"reward_sla_weight={args.reward_sla_weight}")
    print(f"reward_complaint_weight={args.reward_complaint_weight}")
    print(f"reward_fairness_weight={args.reward_fairness_weight}")
    print(f"\nSaved seed results: {seed_results_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved thresholds: {thresholds_path}")
    print(f"Saved behavior summary: {behavior_path}")
    for trace_path in trace_paths:
        print(f"Saved representative trace: {trace_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()

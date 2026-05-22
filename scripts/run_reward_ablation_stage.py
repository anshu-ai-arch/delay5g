"""Run reward-component ablation sweeps in fresh stage folders."""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MPL_CONFIG_DIR = PROJECT_ROOT / ".mplconfig"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_DELAYS = [0, 8, 10, 14, 20]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the reward-ablation stage runner."""

    parser = argparse.ArgumentParser(
        description="Run non-destructive reward-ablation sweeps for PPO.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="reward_ablation_stage",
        help="Short label used in output folder names.",
    )
    parser.add_argument(
        "--delays",
        type=int,
        nargs="+",
        default=DEFAULT_DELAYS,
        help="Complaint delays for the ablation sweep.",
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
        "--trace-delays",
        type=int,
        nargs="+",
        default=[8, 10, 14],
        help="Delays for representative trace export inside each ablation.",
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
            "No further ablation commands were run."
        )


def build_stage_paths(tag: str, base_results_dir: Path, base_models_dir: Path) -> tuple[Path, Path]:
    """Create timestamped output directories for one ablation stage run."""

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
    """Run the required stability checks before the ablation sweep."""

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
            "/tmp/delay5g_ablation_stage_smoke.zip",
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


def make_ablation_specs() -> list[dict[str, object]]:
    """Return the supported reward ablation configurations."""

    return [
        {
            "ablation": "full_reward",
            "reward_profile": "baseline",
            "reward_sla_weight": None,
            "reward_complaint_weight": None,
            "reward_fairness_weight": None,
            "note": "Baseline reward with all default components enabled.",
        },
        {
            "ablation": "no_fairness_penalty",
            "reward_profile": "baseline",
            "reward_sla_weight": None,
            "reward_complaint_weight": None,
            "reward_fairness_weight": 0.0,
            "note": "Fairness penalty removed while keeping the rest unchanged.",
        },
        {
            "ablation": "no_delayed_complaint_penalty",
            "reward_profile": "baseline",
            "reward_sla_weight": None,
            "reward_complaint_weight": 0.0,
            "reward_fairness_weight": None,
            "note": "Delayed complaint penalty removed from the proxy reward.",
        },
        {
            "ablation": "no_sla_penalty",
            "reward_profile": "baseline",
            "reward_sla_weight": 0.0,
            "reward_complaint_weight": None,
            "reward_fairness_weight": None,
            "note": "Immediate SLA penalty removed from the proxy reward.",
        },
    ]


def mean_std_ci95(series: pd.Series) -> tuple[float, float, float]:
    """Return mean, sample std, and 95% CI half-width for one series."""

    values = series.astype(float)
    mean = float(values.mean())
    if len(values) <= 1:
        return mean, 0.0, 0.0
    std = float(values.std(ddof=1))
    ci95 = float(1.96 * std / math.sqrt(len(values)))
    return mean, std, ci95


def build_combined_summary(seed_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate one row per ablation/delay with mean/std/CI across seeds."""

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
    for (ablation, delay), group_df in seed_df.groupby(["ablation", "delay"], sort=True):
        row: dict[str, float | str] = {
            "ablation": str(ablation),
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
    return pd.DataFrame(rows).sort_values(["ablation", "delay"]).reset_index(drop=True)


def main() -> None:
    """Run all reward ablations into one fresh timestamped stage folder."""

    args = parse_args()
    results_dir, models_dir = build_stage_paths(
        tag=args.tag,
        base_results_dir=args.base_results_dir,
        base_models_dir=args.base_models_dir,
    )

    print("Created reward-ablation stage directories")
    print(f"- results: {results_dir}")
    print(f"- models:  {models_dir}")

    if args.run_preflight:
        run_preflight_checks()

    python = sys.executable
    ablation_specs = make_ablation_specs()
    combined_seed_frames: list[pd.DataFrame] = []
    manifest_rows: list[dict[str, object]] = []

    for spec in ablation_specs:
        ablation_name = str(spec["ablation"])
        ablation_results_dir = results_dir / ablation_name
        ablation_models_dir = models_dir / ablation_name
        ablation_results_dir.mkdir(parents=True, exist_ok=False)
        ablation_models_dir.mkdir(parents=True, exist_ok=False)

        command = [
            python,
            "-m",
            "training.delay_sweep_ppo",
            "--reward-profile",
            str(spec["reward_profile"]),
            "--results-dir",
            str(ablation_results_dir),
            "--models-dir",
            str(ablation_models_dir),
            "--output-prefix",
            "final_ppo",
            "--timesteps",
            str(args.timesteps),
            "--episodes",
            str(args.episodes),
            "--num-seeds",
            str(args.num_seeds),
            "--seed",
            str(args.seed),
            "--delays",
            *[str(delay) for delay in args.delays],
            "--trace-delays",
            *[str(delay) for delay in args.trace_delays],
        ]
        if spec["reward_sla_weight"] is not None:
            command.extend(["--reward-sla-weight", str(spec["reward_sla_weight"])])
        if spec["reward_complaint_weight"] is not None:
            command.extend(
                ["--reward-complaint-weight", str(spec["reward_complaint_weight"])]
            )
        if spec["reward_fairness_weight"] is not None:
            command.extend(
                ["--reward-fairness-weight", str(spec["reward_fairness_weight"])]
            )

        run_command(command, label=f"ablation_{ablation_name}")

        seed_results_path = ablation_results_dir / "final_ppo_delay_seed_results.csv"
        seed_df = pd.read_csv(seed_results_path)
        seed_df["ablation"] = ablation_name
        seed_df["reward_profile"] = str(spec["reward_profile"])
        seed_df["reward_sla_weight_override"] = (
            float(spec["reward_sla_weight"])
            if spec["reward_sla_weight"] is not None
            else float("nan")
        )
        seed_df["reward_complaint_weight_override"] = (
            float(spec["reward_complaint_weight"])
            if spec["reward_complaint_weight"] is not None
            else float("nan")
        )
        seed_df["reward_fairness_weight_override"] = (
            float(spec["reward_fairness_weight"])
            if spec["reward_fairness_weight"] is not None
            else float("nan")
        )
        combined_seed_frames.append(seed_df)

        manifest_rows.append(
            {
                "ablation": ablation_name,
                "reward_profile": spec["reward_profile"],
                "reward_sla_weight_override": spec["reward_sla_weight"],
                "reward_complaint_weight_override": spec["reward_complaint_weight"],
                "reward_fairness_weight_override": spec["reward_fairness_weight"],
                "note": spec["note"],
            }
        )

    combined_seed_df = pd.concat(combined_seed_frames, ignore_index=True)
    combined_summary_df = build_combined_summary(combined_seed_df)

    combined_seed_path = results_dir / "final_reward_ablation_seed_results.csv"
    combined_summary_path = results_dir / "final_reward_ablation_summary.csv"
    manifest_path = results_dir / "final_reward_ablation_manifest.csv"
    combined_seed_df.to_csv(combined_seed_path, index=False)
    combined_summary_df.to_csv(combined_summary_path, index=False)
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)

    plot_command = [
        python,
        "scripts/plot_reward_ablation_results.py",
        "--summary-csv",
        str(combined_summary_path),
        "--output-dir",
        str(results_dir / "final_plots"),
        "--error-bar",
        "ci95",
    ]
    run_command(plot_command, label="reward_ablation_plot_generation")

    print("\nReward ablation stage completed successfully")
    print(f"- results directory: {results_dir}")
    print(f"- models directory:  {models_dir}")
    print(f"- combined seed results: {combined_seed_path}")
    print(f"- combined summary: {combined_summary_path}")
    print(f"- ablation manifest: {manifest_path}")
    print(
        "- note: a separate 'no starvation-related complaint influence' ablation "
        "was not added because complaint-buffer source weighting is not a standalone "
        "reward flag in the current stable environment."
    )


if __name__ == "__main__":
    main()

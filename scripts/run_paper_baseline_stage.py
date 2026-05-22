"""Run the baseline paper-stage PPO experiments in fresh output folders.

This script preserves the existing environment and experiment code paths while
adding a safe orchestration layer for the next paper-validation stage:

- creates timestamped result/model directories
- optionally runs required preflight checks
- launches the baseline PPO delay sweep with explicit reward-profile settings

It never overwrites the existing `results/final_*` artifacts unless the user
explicitly points it at those folders.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MPL_CONFIG_DIR = PROJECT_ROOT / ".mplconfig"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_DELAYS = [0, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the baseline paper-stage runner."""

    parser = argparse.ArgumentParser(
        description="Run baseline PPO paper-stage experiments in fresh folders.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="baseline_stage",
        help="Short label used in output folder names.",
    )
    parser.add_argument(
        "--delays",
        type=int,
        nargs="+",
        default=DEFAULT_DELAYS,
        help="Complaint delays for the PPO sweep.",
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
        help="Optional list of delays for representative collapse trace export.",
    )
    parser.add_argument(
        "--reward-profile",
        type=str,
        default="baseline",
        choices=("baseline", "weakened_proxy"),
        help="Reward profile passed into the PPO sweep.",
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
            "No further stage commands were run."
        )


def build_stage_paths(tag: str, base_results_dir: Path, base_models_dir: Path) -> tuple[Path, Path]:
    """Create timestamped output directories for one stage run."""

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
            "/tmp/delay5g_stage_smoke.zip",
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


def resolve_trace_delays(args: argparse.Namespace) -> list[int]:
    """Return the ordered unique list of trace delays requested for this stage."""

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


def main() -> None:
    """Create fresh output folders and launch the baseline PPO delay sweep."""

    args = parse_args()
    results_dir, models_dir = build_stage_paths(
        tag=args.tag,
        base_results_dir=args.base_results_dir,
        base_models_dir=args.base_models_dir,
    )

    print("Created stage run directories")
    print(f"- results: {results_dir}")
    print(f"- models:  {models_dir}")

    if args.run_preflight:
        run_preflight_checks()

    python = sys.executable
    trace_delays = resolve_trace_delays(args)
    sweep_command = [
        python,
        "-m",
        "training.delay_sweep_ppo",
        "--reward-profile",
        args.reward_profile,
        "--results-dir",
        str(results_dir),
        "--models-dir",
        str(models_dir),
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
    ]
    if trace_delays:
        sweep_command.extend(["--trace-delays", *[str(delay) for delay in trace_delays]])
    run_command(sweep_command, label="baseline_delay_sweep")

    plot_command = [
        python,
        "scripts/plot_delay_results.py",
        "--summary-csv",
        str(results_dir / "final_ppo_delay_summary.csv"),
        "--output-dir",
        str(results_dir / "final_plots"),
        "--error-bar",
        "ci95",
    ]
    run_command(plot_command, label="baseline_plot_generation")

    trace_csvs = sorted(results_dir.glob("final_trace_delay_*_seed_*.csv"))
    if trace_csvs:
        trace_plot_command = [
            python,
            "scripts/plot_trace_bundle.py",
            "--trace-csvs",
            *[str(path) for path in trace_csvs],
            "--output-dir",
            str(results_dir / "final_plots"),
        ]
        run_command(trace_plot_command, label="trace_plot_generation")

        failure_mode_command = [
            python,
            "scripts/analyze_failure_modes.py",
            "--seed-results-csv",
            str(results_dir / "final_ppo_delay_seed_results.csv"),
            "--trace-csvs",
            *[str(path) for path in trace_csvs],
            "--output-csv",
            str(results_dir / "final_failure_mode_counts.csv"),
            "--output-dir",
            str(results_dir / "final_plots"),
        ]
        run_command(failure_mode_command, label="failure_mode_analysis")

    stats_command = [
        python,
        "scripts/run_statistical_tests.py",
        "--seed-results-csv",
        str(results_dir / "final_ppo_delay_seed_results.csv"),
        "--output-csv",
        str(results_dir / "final_statistical_tests.csv"),
    ]
    run_command(stats_command, label="statistical_tests")

    print("\nStage run completed successfully")
    print(f"- results directory: {results_dir}")
    print(f"- models directory:  {models_dir}")


if __name__ == "__main__":
    main()

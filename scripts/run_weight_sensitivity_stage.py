"""Run reward-weight sensitivity sweeps in fresh stage folders."""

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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from delay5g.utils.config import make_reward_weights

MPL_CONFIG_DIR = PROJECT_ROOT / ".mplconfig"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_DELAYS = [0, 8, 10, 14, 20]
WEIGHT_FAMILIES = ("complaint", "fairness", "sla")
SCALES = (0.5, 1.0, 2.0)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the weight-sensitivity stage runner."""

    parser = argparse.ArgumentParser(
        description="Run non-destructive reward-weight sensitivity sweeps for PPO.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="weight_sensitivity_stage",
        help="Short label used in output folder names.",
    )
    parser.add_argument(
        "--delays",
        type=int,
        nargs="+",
        default=DEFAULT_DELAYS,
        help="Complaint delays for the sensitivity sweep.",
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
        default=[10],
        help="Delays for representative trace export inside each sweep.",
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
            "No further sensitivity commands were run."
        )


def build_stage_paths(tag: str, base_results_dir: Path, base_models_dir: Path) -> tuple[Path, Path]:
    """Create timestamped output directories for one sensitivity stage run."""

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
    """Run the required stability checks before the sensitivity sweep."""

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
            "/tmp/delay5g_weight_sensitivity_smoke.zip",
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


def scale_tag(scale: float) -> str:
    """Return a filesystem-safe label for one scale."""

    return f"x{scale:.1f}".replace(".", "_")


def base_reward_weights() -> tuple[float, float, float]:
    """Return the baseline complaint, fairness, and SLA weights."""

    weights = make_reward_weights("baseline")
    return (
        float(weights.delayed_complaint),
        float(weights.fairness),
        float(weights.sla_violation),
    )


def make_sensitivity_specs() -> list[dict[str, object]]:
    """Return the reward-weight sensitivity specifications."""

    complaint_base, fairness_base, sla_base = base_reward_weights()
    specs: list[dict[str, object]] = [
        {
            "run_label": "baseline_shared",
            "weight_family": "baseline_shared",
            "weight_scale": 1.0,
            "reward_complaint_weight": None,
            "reward_fairness_weight": None,
            "reward_sla_weight": None,
            "effective_weight_value": float("nan"),
            "baseline_weight_value": float("nan"),
            "note": "Shared baseline reused across all weight families.",
        }
    ]

    for scale in (0.5, 2.0):
        specs.extend(
            [
                {
                    "run_label": f"complaint_{scale_tag(scale)}",
                    "weight_family": "complaint",
                    "weight_scale": scale,
                    "reward_complaint_weight": complaint_base * scale,
                    "reward_fairness_weight": None,
                    "reward_sla_weight": None,
                    "effective_weight_value": complaint_base * scale,
                    "baseline_weight_value": complaint_base,
                    "note": "Vary complaint penalty weight only.",
                },
                {
                    "run_label": f"fairness_{scale_tag(scale)}",
                    "weight_family": "fairness",
                    "weight_scale": scale,
                    "reward_complaint_weight": None,
                    "reward_fairness_weight": fairness_base * scale,
                    "reward_sla_weight": None,
                    "effective_weight_value": fairness_base * scale,
                    "baseline_weight_value": fairness_base,
                    "note": "Vary fairness penalty weight only.",
                },
                {
                    "run_label": f"sla_{scale_tag(scale)}",
                    "weight_family": "sla",
                    "weight_scale": scale,
                    "reward_complaint_weight": None,
                    "reward_fairness_weight": None,
                    "reward_sla_weight": sla_base * scale,
                    "effective_weight_value": sla_base * scale,
                    "baseline_weight_value": sla_base,
                    "note": "Vary SLA penalty weight only.",
                },
            ]
        )
    return specs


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
    """Aggregate one row per weight family / scale / delay with mean/std/CI."""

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
    group_columns = ["weight_family", "weight_scale", "delay"]
    for (family, scale, delay), group_df in seed_df.groupby(group_columns, sort=True):
        row: dict[str, float | str] = {
            "weight_family": str(family),
            "weight_scale": float(scale),
            "delay": float(delay),
            "num_seeds": float(len(group_df)),
            "evaluation_episodes": float(group_df["evaluation_episodes"].iloc[0]),
            "effective_weight_value": float(group_df["effective_weight_value"].iloc[0]),
            "baseline_weight_value": float(group_df["baseline_weight_value"].iloc[0]),
            "run_label": str(group_df["run_label"].iloc[0]),
            "is_shared_baseline": bool(group_df["is_shared_baseline"].iloc[0]),
        }
        for metric in metric_names:
            mean, std, ci95 = mean_std_ci95(group_df[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_ci95"] = ci95
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_columns).reset_index(drop=True)


def expand_baseline_for_all_families(seed_df: pd.DataFrame) -> pd.DataFrame:
    """Duplicate the shared baseline rows across all weight families."""

    baseline_df = seed_df[seed_df["run_label"] == "baseline_shared"].copy()
    expanded_frames: list[pd.DataFrame] = []
    complaint_base, fairness_base, sla_base = base_reward_weights()
    base_values = {
        "complaint": complaint_base,
        "fairness": fairness_base,
        "sla": sla_base,
    }
    for family in WEIGHT_FAMILIES:
        family_df = baseline_df.copy()
        family_df["weight_family"] = family
        family_df["weight_scale"] = 1.0
        family_df["effective_weight_value"] = base_values[family]
        family_df["baseline_weight_value"] = base_values[family]
        family_df["is_shared_baseline"] = True
        expanded_frames.append(family_df)

    non_baseline_df = seed_df[seed_df["run_label"] != "baseline_shared"].copy()
    return pd.concat([non_baseline_df, *expanded_frames], ignore_index=True)


def main() -> None:
    """Run all reward-weight sensitivity sweeps into one stage folder."""

    args = parse_args()
    results_dir, models_dir = build_stage_paths(
        tag=args.tag,
        base_results_dir=args.base_results_dir,
        base_models_dir=args.base_models_dir,
    )

    print("Created weight-sensitivity stage directories")
    print(f"- results: {results_dir}")
    print(f"- models:  {models_dir}")

    if args.run_preflight:
        run_preflight_checks()

    python = sys.executable
    sensitivity_specs = make_sensitivity_specs()
    collected_seed_frames: list[pd.DataFrame] = []
    manifest_rows: list[dict[str, object]] = []

    for spec in sensitivity_specs:
        run_label = str(spec["run_label"])
        run_results_dir = results_dir / run_label
        run_models_dir = models_dir / run_label
        run_results_dir.mkdir(parents=True, exist_ok=False)
        run_models_dir.mkdir(parents=True, exist_ok=False)

        command = [
            python,
            "-m",
            "training.delay_sweep_ppo",
            "--reward-profile",
            "baseline",
            "--results-dir",
            str(run_results_dir),
            "--models-dir",
            str(run_models_dir),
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
        if spec["reward_complaint_weight"] is not None:
            command.extend(
                ["--reward-complaint-weight", str(spec["reward_complaint_weight"])]
            )
        if spec["reward_fairness_weight"] is not None:
            command.extend(
                ["--reward-fairness-weight", str(spec["reward_fairness_weight"])]
            )
        if spec["reward_sla_weight"] is not None:
            command.extend(["--reward-sla-weight", str(spec["reward_sla_weight"])])

        run_command(command, label=f"weight_sensitivity_{run_label}")

        seed_results_path = run_results_dir / "final_ppo_delay_seed_results.csv"
        seed_df = pd.read_csv(seed_results_path)
        seed_df["run_label"] = run_label
        seed_df["weight_family"] = str(spec["weight_family"])
        seed_df["weight_scale"] = float(spec["weight_scale"])
        seed_df["effective_weight_value"] = float(spec["effective_weight_value"])
        seed_df["baseline_weight_value"] = float(spec["baseline_weight_value"])
        seed_df["is_shared_baseline"] = bool(run_label == "baseline_shared")
        collected_seed_frames.append(seed_df)

        manifest_rows.append(
            {
                "run_label": run_label,
                "weight_family": spec["weight_family"],
                "weight_scale": spec["weight_scale"],
                "reward_complaint_weight": spec["reward_complaint_weight"],
                "reward_fairness_weight": spec["reward_fairness_weight"],
                "reward_sla_weight": spec["reward_sla_weight"],
                "effective_weight_value": spec["effective_weight_value"],
                "baseline_weight_value": spec["baseline_weight_value"],
                "note": spec["note"],
            }
        )

    raw_seed_df = pd.concat(collected_seed_frames, ignore_index=True)
    expanded_seed_df = expand_baseline_for_all_families(raw_seed_df)
    summary_df = build_combined_summary(expanded_seed_df)

    raw_seed_path = results_dir / "final_weight_sensitivity_raw_runs.csv"
    results_path = results_dir / "final_weight_sensitivity_results.csv"
    summary_path = results_dir / "final_weight_sensitivity_summary.csv"
    manifest_path = results_dir / "final_weight_sensitivity_manifest.csv"
    raw_seed_df.to_csv(raw_seed_path, index=False)
    expanded_seed_df.to_csv(results_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)

    plot_command = [
        python,
        "scripts/plot_weight_sensitivity_results.py",
        "--summary-csv",
        str(summary_path),
        "--output-dir",
        str(results_dir / "final_plots"),
        "--error-bar",
        "ci95",
    ]
    run_command(plot_command, label="weight_sensitivity_plot_generation")

    print("\nWeight sensitivity stage completed successfully")
    print(f"- results directory: {results_dir}")
    print(f"- models directory:  {models_dir}")
    print(f"- raw run results: {raw_seed_path}")
    print(f"- expanded sensitivity results: {results_path}")
    print(f"- summary: {summary_path}")
    print(f"- manifest: {manifest_path}")


if __name__ == "__main__":
    main()

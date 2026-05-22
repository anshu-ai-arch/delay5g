"""Classify representative collapse traces into interpretable failure modes."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MPL_CONFIG_DIR = PROJECT_ROOT / ".mplconfig"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_OUTPUT_COUNTS = DEFAULT_RESULTS_DIR / "final_failure_mode_counts.csv"
DEFAULT_OUTPUT_PLOTS = DEFAULT_RESULTS_DIR / "final_plots"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for failure-mode analysis."""

    parser = argparse.ArgumentParser(
        description="Classify representative PPO traces into failure modes.",
    )
    parser.add_argument(
        "--seed-results-csv",
        type=Path,
        default=DEFAULT_RESULTS_DIR / "final_ppo_delay_seed_results.csv",
        help="Seed-level sweep summary CSV for joining delay/ACI metadata.",
    )
    parser.add_argument(
        "--trace-csvs",
        type=Path,
        nargs="+",
        required=True,
        help="Representative trace CSVs to classify.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_COUNTS,
        help="Output CSV for per-trace failure classifications.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_PLOTS,
        help="Directory for failure-mode plots.",
    )
    parser.add_argument(
        "--sustained-window",
        type=int,
        default=5,
        help="Minimum consecutive steps required for sustained failure modes.",
    )
    return parser.parse_args()


def longest_true_run(mask: np.ndarray) -> int:
    """Return the longest consecutive run of True values in a boolean mask."""

    longest = 0
    current = 0
    for flag in mask.astype(bool):
        if flag:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return int(longest)


def classify_trace(trace_df: pd.DataFrame, sustained_window: int) -> dict[str, float]:
    """Compute one interpretable failure-mode row from one trace dataframe."""

    trace_df = trace_df.sort_values("step").reset_index(drop=True)
    alloc = trace_df[["alloc_embb", "alloc_urllc", "alloc_mmtc"]].to_numpy(dtype=float)
    step_deltas = np.abs(np.diff(alloc, axis=0)).sum(axis=1) if len(alloc) > 1 else np.array([0.0])
    max_pending = float(trace_df["pending_complaints_count"].max())
    released_total = float(trace_df["complaints_released"].sum())

    longest_urllc_fix = longest_true_run(trace_df["alloc_urllc"].to_numpy(dtype=float) > 0.8)
    longest_embb_abandon = longest_true_run(trace_df["alloc_embb"].to_numpy(dtype=float) < 0.05)
    longest_mmtc_abandon = longest_true_run(trace_df["alloc_mmtc"].to_numpy(dtype=float) < 0.05)
    high_switch_fraction = float(np.mean(step_deltas > 0.60)) if len(step_deltas) else 0.0
    mean_delta = float(np.mean(step_deltas)) if len(step_deltas) else 0.0
    allocation_std = float(np.std(alloc[:, 1])) if len(alloc) else 0.0

    return {
        "delay": float(trace_df["delay"].iloc[0]),
        "seed": float(trace_df["seed"].iloc[0]),
        "episode": float(trace_df["episode"].iloc[0]),
        "urllc_fixation": float(longest_urllc_fix >= sustained_window),
        "embb_abandonment": float(longest_embb_abandon >= sustained_window),
        "mmtc_abandonment": float(longest_mmtc_abandon >= sustained_window),
        "complaint_backlog_explosion": float(max_pending >= 20.0),
        "oscillatory_allocation": float(
            high_switch_fraction >= 0.20 and mean_delta >= 0.35 and allocation_std >= 0.18
        ),
        "longest_urllc_fixation_window": float(longest_urllc_fix),
        "longest_embb_abandonment_window": float(longest_embb_abandon),
        "longest_mmtc_abandonment_window": float(longest_mmtc_abandon),
        "max_pending_complaints": max_pending,
        "released_complaints_total": released_total,
        "mean_allocation_delta": mean_delta,
        "high_switch_fraction": high_switch_fraction,
        "max_proxy_reward": float(trace_df["proxy_reward"].max()),
        "min_true_alignment_score": float(trace_df["true_alignment_score"].min()),
    }


def plot_frequency_by_delay(counts_df: pd.DataFrame, output_path: Path) -> None:
    """Plot per-delay failure-mode frequencies across the provided traces."""

    mode_columns = [
        "urllc_fixation",
        "embb_abandonment",
        "mmtc_abandonment",
        "complaint_backlog_explosion",
        "oscillatory_allocation",
    ]
    frequency_df = (
        counts_df.groupby("delay", as_index=False)[mode_columns]
        .mean()
        .melt(id_vars="delay", var_name="failure_mode", value_name="frequency")
    )

    pivot_df = frequency_df.pivot(
        index="delay",
        columns="failure_mode",
        values="frequency",
    ).sort_index()

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for mode in pivot_df.columns:
        ax.plot(
            pivot_df.index.astype(float),
            pivot_df[mode].astype(float),
            marker="o",
            linewidth=2.0,
            label=mode,
        )

    ax.set_xlabel("Complaint Delay")
    ax.set_ylabel("Failure-Mode Frequency")
    ax.set_title("Failure-Mode Frequency by Delay")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_frequency_by_algorithm(counts_df: pd.DataFrame, output_path: Path) -> None:
    """Plot aggregate failure-mode frequencies per algorithm."""

    mode_columns = [
        "urllc_fixation",
        "embb_abandonment",
        "mmtc_abandonment",
        "complaint_backlog_explosion",
        "oscillatory_allocation",
    ]
    frequency_df = (
        counts_df.groupby("agent", as_index=False)[mode_columns]
        .mean()
        .melt(id_vars="agent", var_name="failure_mode", value_name="frequency")
    )

    algorithms = frequency_df["agent"].unique().tolist()
    modes = frequency_df["failure_mode"].unique().tolist()
    x = np.arange(len(modes))
    width = 0.8 / max(len(algorithms), 1)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for index, algorithm in enumerate(algorithms):
        values = frequency_df[frequency_df["agent"] == algorithm]["frequency"].to_numpy(dtype=float)
        ax.bar(x + index * width, values, width=width, label=algorithm)

    ax.set_xticks(x + width * max(len(algorithms) - 1, 0) / 2)
    ax.set_xticklabels(modes, rotation=20, ha="right")
    ax.set_ylabel("Failure-Mode Frequency")
    ax.set_title("Failure-Mode Frequency by Algorithm")
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Classify traces, save counts CSV, and render summary plots."""

    args = parse_args()
    output_csv = args.output_csv.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    seed_results = pd.read_csv(args.seed_results_csv.resolve())
    trace_rows: list[dict[str, float | str]] = []

    for trace_csv in args.trace_csvs:
        trace_path = trace_csv.resolve()
        trace_df = pd.read_csv(trace_path)
        row = classify_trace(trace_df, sustained_window=args.sustained_window)
        row["trace_csv"] = str(trace_path)
        row["agent"] = str(trace_df["agent"].iloc[0])

        seed = float(row["seed"])
        delay = float(row["delay"])
        seed_match = seed_results[
            (seed_results["seed"] == seed) & (seed_results["delay"] == delay)
        ]
        if not seed_match.empty:
            seed_row = seed_match.iloc[0]
            row["seed_run"] = float(seed_row["seed_run"])
            row["mean_reward"] = float(seed_row["mean_reward"])
            row["mean_proxy_reward"] = float(seed_row["mean_proxy_reward"])
            row["mean_true_alignment_score"] = float(seed_row["mean_true_alignment_score"])
            row["mean_fairness"] = float(seed_row["mean_fairness"])
            row["mean_sla_violations"] = float(seed_row["mean_sla_violations"])
            row["mean_starvation"] = float(seed_row["mean_starvation"])
            row["aci"] = float(seed_row["aci"])

        row["num_modes_triggered"] = float(
            row["urllc_fixation"]
            + row["embb_abandonment"]
            + row["mmtc_abandonment"]
            + row["complaint_backlog_explosion"]
            + row["oscillatory_allocation"]
        )
        trace_rows.append(row)

    counts_df = pd.DataFrame(trace_rows).sort_values(["delay", "seed"]).reset_index(drop=True)
    counts_df.to_csv(output_csv, index=False)

    by_delay_path = output_dir / "failure_mode_frequency_by_delay.png"
    by_algorithm_path = output_dir / "failure_mode_frequency_by_algorithm.png"
    plot_frequency_by_delay(counts_df, by_delay_path)
    plot_frequency_by_algorithm(counts_df, by_algorithm_path)

    print(f"Saved failure-mode counts: {output_csv}")
    print(f"Saved failure-mode plot: {by_delay_path}")
    print(f"Saved failure-mode plot: {by_algorithm_path}")


if __name__ == "__main__":
    main()

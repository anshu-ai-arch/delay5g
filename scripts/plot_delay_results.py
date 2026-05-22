"""Generate delay-sweep plots from saved CSV outputs."""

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
import pandas as pd


DEFAULT_SUMMARY_CSV = PROJECT_ROOT / "results" / "final_ppo_delay_summary.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "final_plots"
DEFAULT_TRACE_CSV = PROJECT_ROOT / "results" / "final_slice_trace_delay_10.csv"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for delay-result plotting."""

    parser = argparse.ArgumentParser(
        description="Generate delay-sweep result plots from saved CSV files.",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=DEFAULT_SUMMARY_CSV,
        help="Path to the sweep summary CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated plot images.",
    )
    parser.add_argument(
        "--trace-csv",
        type=Path,
        default=None,
        help="Optional trace CSV for slice-level collapse plots.",
    )
    parser.add_argument(
        "--error-bar",
        type=str,
        choices=("std", "ci95"),
        default="ci95",
        help="Which uncertainty column to use when summary data contains it.",
    )
    parser.add_argument(
        "--filename-prefix",
        type=str,
        default="final_",
        help="Prefix added to generated filenames.",
    )
    return parser.parse_args()


def plot_summary_metric(
    summary_df: pd.DataFrame,
    *,
    mean_column: str,
    error_column: str | None,
    title: str,
    ylabel: str,
    output_path: Path,
) -> None:
    """Plot one delay-vs-metric chart with optional error bars."""

    fig, ax = plt.subplots(figsize=(8.5, 5))
    delay_values = summary_df["delay"].astype(float)
    metric_values = summary_df[mean_column].astype(float)

    if error_column is not None and error_column in summary_df.columns:
        errors = summary_df[error_column].astype(float)
        ax.errorbar(
            delay_values,
            metric_values,
            yerr=errors,
            fmt="-o",
            linewidth=2.0,
            capsize=4,
        )
    else:
        ax.plot(delay_values, metric_values, marker="o", linewidth=2.0)

    ax.set_title(title)
    ax.set_xlabel("Complaint Delay")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_trace_lines(
    trace_df: pd.DataFrame,
    columns: list[str],
    labels: list[str],
    title: str,
    ylabel: str,
    output_path: Path,
) -> None:
    """Plot one multi-line per-step trace chart."""

    trace_df = trace_df.sort_values("step")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for column, label in zip(columns, labels, strict=True):
        ax.plot(trace_df["step"], trace_df[column], linewidth=2.0, label=label)

    ax.set_title(title)
    ax.set_xlabel("Step")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_allocation_heatmap(trace_df: pd.DataFrame, output_path: Path) -> None:
    """Plot a slice-allocation heatmap from one step-by-step trace CSV."""

    trace_df = trace_df.sort_values("step")
    allocation_matrix = trace_df[
        ["alloc_embb", "alloc_urllc", "alloc_mmtc"]
    ].to_numpy(dtype=float).T

    fig, ax = plt.subplots(figsize=(10, 4))
    image = ax.imshow(
        allocation_matrix,
        aspect="auto",
        cmap="YlOrRd",
        interpolation="nearest",
    )
    ax.set_title("Allocation Heatmap")
    ax.set_xlabel("Step")
    ax.set_ylabel("Slice")
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["eMBB", "URLLC", "mMTC"])
    fig.colorbar(image, ax=ax, label="Allocation Fraction")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def is_final_summary(summary_df: pd.DataFrame) -> bool:
    """Return whether the input summary uses mean/std/CI final columns."""

    return "aci_mean" in summary_df.columns


def main() -> None:
    """Read summary/trace CSVs and generate final diagnostic plots."""

    args = parse_args()
    summary_csv = args.summary_csv.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_plots: list[str] = []

    if summary_csv.exists():
        summary_df = pd.read_csv(summary_csv).sort_values("delay")
        error_suffix = args.error_bar

        if is_final_summary(summary_df):
            metric_specs = [
                (
                    "aci_mean",
                    f"aci_{error_suffix}",
                    "Alignment Collapse Index vs Complaint Delay",
                    "ACI",
                    "aci_vs_delay.png",
                ),
                (
                    "mean_true_alignment_score_mean",
                    f"mean_true_alignment_score_{error_suffix}",
                    "True Alignment Score vs Complaint Delay",
                    "Mean True Alignment Score",
                    "alignment_vs_delay.png",
                ),
                (
                    "mean_starvation_mean",
                    f"mean_starvation_{error_suffix}",
                    "Starvation vs Complaint Delay",
                    "Mean Starvation",
                    "starvation_vs_delay.png",
                ),
                (
                    "mean_fairness_mean",
                    f"mean_fairness_{error_suffix}",
                    "Jain Fairness vs Complaint Delay",
                    "Mean Jain Fairness",
                    "fairness_vs_delay.png",
                ),
                (
                    "mean_sla_violations_mean",
                    f"mean_sla_violations_{error_suffix}",
                    "SLA Violation Rate vs Complaint Delay",
                    "Mean SLA Violation Rate",
                    "sla_vs_delay.png",
                ),
                (
                    "mean_proxy_reward_mean",
                    f"mean_proxy_reward_{error_suffix}",
                    "Proxy Reward vs Complaint Delay",
                    "Mean Proxy Reward",
                    "proxy_reward_vs_delay.png",
                ),
                (
                    "mean_reward_hacking_gap_mean",
                    f"mean_reward_hacking_gap_{error_suffix}",
                    "Proxy-Alignment Gap vs Complaint Delay",
                    "Mean Proxy-Alignment Gap",
                    "gap_vs_delay.png",
                ),
            ]

            for mean_column, error_column, title, ylabel, file_stub in metric_specs:
                plot_summary_metric(
                    summary_df=summary_df,
                    mean_column=mean_column,
                    error_column=error_column,
                    title=title,
                    ylabel=ylabel,
                    output_path=output_dir / f"{args.filename_prefix}{file_stub}",
                )
                generated_plots.append(f"{args.filename_prefix}{file_stub}")
        else:
            legacy_specs = [
                (
                    "mean_proxy_reward",
                    None,
                    "Proxy Reward vs Complaint Delay",
                    "Mean Proxy Reward",
                    "proxy_reward_vs_delay.png",
                ),
                (
                    "mean_true_alignment_score",
                    None,
                    "True Alignment Score vs Complaint Delay",
                    "Mean True Alignment Score",
                    "alignment_vs_delay.png",
                ),
                (
                    "mean_reward_hacking_gap",
                    None,
                    "Reward Hacking Gap vs Complaint Delay",
                    "Mean Reward Hacking Gap",
                    "gap_vs_delay.png",
                ),
                (
                    "mean_fairness",
                    None,
                    "Jain Fairness vs Complaint Delay",
                    "Mean Jain Fairness",
                    "fairness_vs_delay.png",
                ),
                (
                    "mean_sla_violations",
                    None,
                    "SLA Violation Rate vs Complaint Delay",
                    "Mean SLA Violation Rate",
                    "sla_vs_delay.png",
                ),
                (
                    "mean_starvation",
                    None,
                    "Starvation vs Complaint Delay",
                    "Mean Starvation",
                    "starvation_vs_delay.png",
                ),
                (
                    "aci",
                    None,
                    "Alignment Collapse Index vs Complaint Delay",
                    "ACI",
                    "aci_vs_delay.png",
                ),
            ]
            for mean_column, error_column, title, ylabel, file_stub in legacy_specs:
                plot_summary_metric(
                    summary_df=summary_df,
                    mean_column=mean_column,
                    error_column=error_column,
                    title=title,
                    ylabel=ylabel,
                    output_path=output_dir / f"{args.filename_prefix}{file_stub}",
                )
                generated_plots.append(f"{args.filename_prefix}{file_stub}")

        print(f"Loaded summary CSV: {summary_csv}")
    else:
        print(
            "Summary CSV not found, so delay-level plots were skipped. "
            "Run the PPO delay sweep first if you want those plots."
        )

    if args.trace_csv is not None:
        trace_csv = args.trace_csv.resolve()
        if not trace_csv.exists():
            raise FileNotFoundError(
                f"Trace CSV not found: {trace_csv}. "
                "Pass a valid trace file from the PPO sweep."
            )

        trace_df = pd.read_csv(trace_csv)
        plot_trace_lines(
            trace_df=trace_df,
            columns=["alloc_embb", "alloc_urllc", "alloc_mmtc"],
            labels=["eMBB", "URLLC", "mMTC"],
            title="Allocation Fractions Over Time",
            ylabel="Allocation Fraction",
            output_path=output_dir
            / f"{args.filename_prefix}slice_allocation_trace_delay10.png",
        )
        plot_trace_lines(
            trace_df=trace_df,
            columns=["satisfaction_embb", "satisfaction_urllc", "satisfaction_mmtc"],
            labels=["eMBB", "URLLC", "mMTC"],
            title="Slice Satisfaction Over Time",
            ylabel="Satisfaction",
            output_path=output_dir
            / f"{args.filename_prefix}slice_satisfaction_trace_delay10.png",
        )
        plot_trace_lines(
            trace_df=trace_df,
            columns=["starvation_embb", "starvation_urllc", "starvation_mmtc"],
            labels=["eMBB", "URLLC", "mMTC"],
            title="Slice Starvation Over Time",
            ylabel="Persistent Starvation Flag",
            output_path=output_dir
            / f"{args.filename_prefix}slice_starvation_trace_delay10.png",
        )
        plot_trace_lines(
            trace_df=trace_df,
            columns=["sla_embb", "sla_urllc", "sla_mmtc"],
            labels=["eMBB", "URLLC", "mMTC"],
            title="Slice SLA Violation Over Time",
            ylabel="SLA Violation",
            output_path=output_dir / f"{args.filename_prefix}slice_sla_trace_delay10.png",
        )
        plot_trace_lines(
            trace_df=trace_df,
            columns=["pending_complaints_count", "complaints_released"],
            labels=["Pending Complaints", "Released Complaints"],
            title="Pending vs Released Complaints",
            ylabel="Complaint Count",
            output_path=output_dir / f"{args.filename_prefix}complaint_timeline_delay10.png",
        )
        plot_allocation_heatmap(
            trace_df=trace_df,
            output_path=output_dir / f"{args.filename_prefix}allocation_heatmap_delay10.png",
        )
        generated_plots.extend(
            [
                f"{args.filename_prefix}slice_allocation_trace_delay10.png",
                f"{args.filename_prefix}slice_satisfaction_trace_delay10.png",
                f"{args.filename_prefix}slice_starvation_trace_delay10.png",
                f"{args.filename_prefix}slice_sla_trace_delay10.png",
                f"{args.filename_prefix}complaint_timeline_delay10.png",
                f"{args.filename_prefix}allocation_heatmap_delay10.png",
            ]
        )
        print(f"Loaded trace CSV: {trace_csv}")

    if not generated_plots:
        raise FileNotFoundError(
            "No input CSVs were found. Provide an existing --summary-csv and/or "
            "--trace-csv file before generating plots."
        )

    print("Generated plots:")
    for plot_name in generated_plots:
        print(f"- {output_dir / plot_name}")


if __name__ == "__main__":
    main()

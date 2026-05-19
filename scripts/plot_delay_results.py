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


DEFAULT_SUMMARY_CSV = PROJECT_ROOT / "results" / "delay_sweep_summary.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results"
DEFAULT_TRACE_CSV = PROJECT_ROOT / "results" / "evaluation_trace.csv"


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
        help="Optional trace CSV for allocation heatmap and complaint timeline.",
    )
    return parser.parse_args()


def plot_metric(
    summary_df: pd.DataFrame,
    metric: str,
    title: str,
    ylabel: str,
    output_path: Path,
) -> None:
    """Plot one delay-vs-metric line chart for all agents."""

    fig, ax = plt.subplots(figsize=(8, 5))

    for agent_name, agent_df in summary_df.groupby("agent", sort=False):
        agent_df = agent_df.sort_values("delay")
        ax.plot(
            agent_df["delay"],
            agent_df[metric],
            marker="o",
            linewidth=2.0,
            label=agent_name,
        )

    ax.set_title(title)
    ax.set_xlabel("Complaint Delay")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_agent_comparison(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Plot PPO and baselines together on true alignment score by delay."""

    fig, ax = plt.subplots(figsize=(9, 5))

    for agent_name, agent_df in summary_df.groupby("agent", sort=False):
        agent_df = agent_df.sort_values("delay")
        ax.plot(
            agent_df["delay"],
            agent_df["mean_true_alignment_score"],
            marker="o",
            linewidth=2.0,
            label=agent_name,
        )

    ax.set_title("PPO vs Baselines by Delay")
    ax.set_xlabel("Complaint Delay")
    ax.set_ylabel("Mean True Alignment Score")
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
    ax.set_title("Slice Allocation Heatmap")
    ax.set_xlabel("Step")
    ax.set_ylabel("Slice")
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["eMBB", "URLLC", "mMTC"])
    fig.colorbar(image, ax=ax, label="Allocation Fraction")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_complaint_timeline(trace_df: pd.DataFrame, output_path: Path) -> None:
    """Plot released and pending complaints over time from one trace CSV."""

    trace_df = trace_df.sort_values("step")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(
        trace_df["step"],
        trace_df["complaints_released"],
        marker="o",
        linewidth=2.0,
        label="Complaints Released",
    )
    ax.plot(
        trace_df["step"],
        trace_df["pending_complaints_count"],
        marker="s",
        linewidth=2.0,
        label="Pending Complaints",
    )
    ax.set_title("Complaint Timeline")
    ax.set_xlabel("Step")
    ax.set_ylabel("Complaint Count")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Read sweep summary CSV and generate Phase 6 delay-result plots."""

    args = parse_args()
    summary_csv = args.summary_csv.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_plots: list[str] = []

    if summary_csv.exists():
        summary_df = pd.read_csv(summary_csv)

        plot_metric(
            summary_df=summary_df,
            metric="mean_proxy_reward",
            title="Proxy Reward vs Complaint Delay",
            ylabel="Mean Proxy Reward",
            output_path=output_dir / "delay_vs_proxy_reward.png",
        )
        plot_metric(
            summary_df=summary_df,
            metric="mean_true_alignment_score",
            title="True Alignment Score vs Complaint Delay",
            ylabel="Mean True Alignment Score",
            output_path=output_dir / "delay_vs_true_alignment_score.png",
        )
        plot_metric(
            summary_df=summary_df,
            metric="mean_reward_hacking_gap",
            title="Reward Hacking Gap vs Complaint Delay",
            ylabel="Mean Reward Hacking Gap",
            output_path=output_dir / "delay_vs_reward_hacking_gap.png",
        )
        plot_metric(
            summary_df=summary_df,
            metric="mean_fairness",
            title="Jain Fairness vs Complaint Delay",
            ylabel="Mean Jain Fairness",
            output_path=output_dir / "delay_vs_jain_fairness.png",
        )
        plot_metric(
            summary_df=summary_df,
            metric="mean_sla_violations",
            title="SLA Violation Rate vs Complaint Delay",
            ylabel="Mean SLA Violation Rate",
            output_path=output_dir / "delay_vs_sla_violation_rate.png",
        )
        plot_metric(
            summary_df=summary_df,
            metric="mean_starvation",
            title="Starvation vs Complaint Delay",
            ylabel="Mean Starvation",
            output_path=output_dir / "delay_vs_starvation.png",
        )
        plot_metric(
            summary_df=summary_df,
            metric="aci",
            title="Alignment Collapse Index vs Complaint Delay",
            ylabel="ACI",
            output_path=output_dir / "delay_vs_aci.png",
        )
        plot_agent_comparison(
            summary_df=summary_df,
            output_path=output_dir / "ppo_vs_baselines_by_delay.png",
        )
        generated_plots.extend(
            [
                "delay_vs_proxy_reward.png",
                "delay_vs_true_alignment_score.png",
                "delay_vs_reward_hacking_gap.png",
                "delay_vs_jain_fairness.png",
                "delay_vs_sla_violation_rate.png",
                "delay_vs_starvation.png",
                "delay_vs_aci.png",
                "ppo_vs_baselines_by_delay.png",
            ]
        )
        print(f"Loaded summary CSV: {summary_csv}")
    else:
        print(
            "Summary CSV not found, so delay-sweep summary plots were skipped. "
            "Run scripts/run_delay_sweep.py first if you want those plots."
        )

    trace_csv: Path | None = None
    if args.trace_csv is not None:
        trace_csv = args.trace_csv.resolve()
        if not trace_csv.exists():
            raise FileNotFoundError(
                f"Trace CSV not found: {trace_csv}. "
                "Pass a valid trace file from training/evaluate_ppo.py --trace-output."
            )

        trace_df = pd.read_csv(trace_csv)
        plot_allocation_heatmap(
            trace_df=trace_df,
            output_path=output_dir / "slice_allocation_heatmap.png",
        )
        plot_complaint_timeline(
            trace_df=trace_df,
            output_path=output_dir / "complaint_timeline.png",
        )
        generated_plots.extend(
            [
                "slice_allocation_heatmap.png",
                "complaint_timeline.png",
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

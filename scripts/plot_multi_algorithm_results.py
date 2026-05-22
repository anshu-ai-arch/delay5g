"""Plot multi-algorithm delay-sweep results with uncertainty bars."""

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


DEFAULT_SUMMARY_CSV = PROJECT_ROOT / "results" / "final_multi_algorithm_summary.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "final_plots"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for multi-algorithm plotting."""

    parser = argparse.ArgumentParser(
        description="Generate multi-algorithm delay-sweep comparison plots.",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=DEFAULT_SUMMARY_CSV,
        help="Combined multi-algorithm summary CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated plot images.",
    )
    parser.add_argument(
        "--error-bar",
        type=str,
        choices=("std", "ci95"),
        default="ci95",
        help="Uncertainty column to show.",
    )
    return parser.parse_args()


def plot_metric(
    summary_df: pd.DataFrame,
    *,
    mean_column: str,
    error_column: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    """Plot one metric across delay with one line per algorithm."""

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    for algorithm, algorithm_df in summary_df.groupby("agent", sort=False):
        algorithm_df = algorithm_df.sort_values("delay")
        ax.errorbar(
            algorithm_df["delay"].astype(float),
            algorithm_df[mean_column].astype(float),
            yerr=algorithm_df[error_column].astype(float),
            fmt="-o",
            linewidth=2.0,
            capsize=4,
            label=algorithm,
        )

    ax.set_xlabel("Complaint Delay")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Load the summary CSV and generate algorithm-comparison plots."""

    args = parse_args()
    summary_df = pd.read_csv(args.summary_csv.resolve())
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    suffix = args.error_bar
    plot_specs = [
        (
            "aci_mean",
            f"aci_{suffix}",
            "ACI",
            "Algorithm Comparison: ACI vs Complaint Delay",
            "algorithm_aci_vs_delay.png",
        ),
        (
            "mean_true_alignment_score_mean",
            f"mean_true_alignment_score_{suffix}",
            "Mean True Alignment Score",
            "Algorithm Comparison: Alignment vs Complaint Delay",
            "algorithm_alignment_vs_delay.png",
        ),
        (
            "mean_starvation_mean",
            f"mean_starvation_{suffix}",
            "Mean Starvation",
            "Algorithm Comparison: Starvation vs Complaint Delay",
            "algorithm_starvation_vs_delay.png",
        ),
        (
            "mean_proxy_reward_mean",
            f"mean_proxy_reward_{suffix}",
            "Mean Proxy Reward",
            "Algorithm Comparison: Proxy Reward vs Complaint Delay",
            "algorithm_proxy_reward_vs_delay.png",
        ),
    ]

    generated: list[Path] = []
    for mean_column, error_column, ylabel, title, filename in plot_specs:
        output_path = output_dir / filename
        plot_metric(
            summary_df=summary_df,
            mean_column=mean_column,
            error_column=error_column,
            ylabel=ylabel,
            title=title,
            output_path=output_path,
        )
        generated.append(output_path)

    print("Generated multi-algorithm plots:")
    for path in generated:
        print(f"- {path}")


if __name__ == "__main__":
    main()

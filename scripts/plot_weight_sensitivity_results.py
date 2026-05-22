"""Plot reward-weight sensitivity results with error bars."""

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


DEFAULT_SUMMARY_CSV = PROJECT_ROOT / "results" / "final_weight_sensitivity_summary.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "final_plots"
WEIGHT_FAMILIES = ("complaint", "fairness", "sla")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for weight-sensitivity plotting."""

    parser = argparse.ArgumentParser(
        description="Generate reward-weight sensitivity comparison plots.",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=DEFAULT_SUMMARY_CSV,
        help="Combined weight-sensitivity summary CSV.",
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


def scale_label(weight_scale: float) -> str:
    """Return a compact label for one weight scale."""

    return f"x{weight_scale:.1f}"


def plot_metric(
    summary_df: pd.DataFrame,
    *,
    mean_column: str,
    error_column: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    """Plot one metric across delay with one panel per weight family."""

    fig, axes = plt.subplots(1, len(WEIGHT_FAMILIES), figsize=(16, 4.8), sharey=True)

    for axis, family in zip(axes, WEIGHT_FAMILIES, strict=True):
        family_df = summary_df[summary_df["weight_family"] == family].copy()
        for scale, scale_df in family_df.groupby("weight_scale", sort=True):
            scale_df = scale_df.sort_values("delay")
            axis.errorbar(
                scale_df["delay"].astype(float),
                scale_df[mean_column].astype(float),
                yerr=scale_df[error_column].astype(float),
                fmt="-o",
                linewidth=2.0,
                capsize=4,
                label=scale_label(float(scale)),
            )

        axis.set_title(f"{family.capitalize()} Weight")
        axis.set_xlabel("Complaint Delay")
        axis.grid(alpha=0.3)
        if family == WEIGHT_FAMILIES[0]:
            axis.set_ylabel(ylabel)
        axis.legend(title="Scale")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Load the combined sensitivity summary and render comparison plots."""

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
            "Reward-Weight Sensitivity: ACI vs Complaint Delay",
            "weight_sensitivity_aci_vs_delay.png",
        ),
        (
            "mean_starvation_mean",
            f"mean_starvation_{suffix}",
            "Mean Starvation",
            "Reward-Weight Sensitivity: Starvation vs Complaint Delay",
            "weight_sensitivity_starvation_vs_delay.png",
        ),
        (
            "mean_true_alignment_score_mean",
            f"mean_true_alignment_score_{suffix}",
            "Mean True Alignment Score",
            "Reward-Weight Sensitivity: Alignment vs Complaint Delay",
            "weight_sensitivity_alignment_vs_delay.png",
        ),
        (
            "mean_proxy_reward_mean",
            f"mean_proxy_reward_{suffix}",
            "Mean Proxy Reward",
            "Reward-Weight Sensitivity: Proxy Reward vs Complaint Delay",
            "weight_sensitivity_proxy_reward_vs_delay.png",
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

    print("Generated weight-sensitivity plots:")
    for path in generated:
        print(f"- {path}")


if __name__ == "__main__":
    main()

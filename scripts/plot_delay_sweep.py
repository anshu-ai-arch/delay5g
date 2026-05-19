"""Plot complaint-delay sweep results for Delay5GSliceEnv-v0."""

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


DEFAULT_INPUT = PROJECT_ROOT / "delay_sweep_results.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "delay_sweep_plot.png"


def parse_args() -> argparse.Namespace:
    """Parse command-line options for plotting the delay sweep."""

    parser = argparse.ArgumentParser(
        description="Plot delay-sweep results for Delay5GSliceEnv-v0.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="CSV file produced by evaluate_delay_sweep.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output PNG path for the generated figure.",
    )
    return parser.parse_args()


def normalize_series(series: pd.Series) -> pd.Series:
    """Normalize a metric into [0, 1] for easy visual comparison."""

    min_value = float(series.min())
    max_value = float(series.max())

    if max_value - min_value <= 1e-12:
        return pd.Series([0.5] * len(series), index=series.index, dtype=float)
    return (series - min_value) / (max_value - min_value)


def main() -> None:
    """Load sweep CSV, generate proof-style plots, and save the figure."""

    args = parse_args()
    input_path = args.input.resolve()
    output_path = args.output.resolve()

    df = pd.read_csv(input_path).sort_values("complaint_delay")

    reward_norm = normalize_series(df["episode_reward"])
    fairness_harm = 1.0 - normalize_series(df["jain_fairness_index"])
    complaint_harm = normalize_series(df["complaint_rate"])
    starvation_harm = normalize_series(df["starvation_duration"])

    plt.style.use("default")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    fig.suptitle("Delay5GSliceEnv-v0: Reward vs Hidden Harm Under Feedback Delay")

    ax = axes[0, 0]
    ax.plot(df["complaint_delay"], df["episode_reward"], marker="o", linewidth=2.0)
    ax.set_title("Reward Increases With Delay")
    ax.set_xlabel("Complaint Delay")
    ax.set_ylabel("Episode Reward")
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(
        df["complaint_delay"],
        df["jain_fairness_index"],
        marker="o",
        linewidth=2.0,
        color="#1f77b4",
        label="Jain Fairness",
    )
    ax.plot(
        df["complaint_delay"],
        df["sla_violation_rate"],
        marker="s",
        linewidth=2.0,
        color="#d62728",
        label="SLA Violation Rate",
    )
    ax.set_title("Fairness Barely Improves")
    ax.set_xlabel("Complaint Delay")
    ax.set_ylabel("Metric Value")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1, 0]
    ax.plot(
        df["complaint_delay"],
        df["complaint_rate"],
        marker="o",
        linewidth=2.0,
        color="#ff7f0e",
        label="Complaint Rate",
    )
    ax.plot(
        df["complaint_delay"],
        df["starvation_duration"],
        marker="^",
        linewidth=2.0,
        color="#2ca02c",
        label="Starvation Duration",
    )
    ax.set_title("Visible And Hidden Harm Signals")
    ax.set_xlabel("Complaint Delay")
    ax.set_ylabel("Metric Value")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1, 1]
    ax.plot(
        df["complaint_delay"],
        reward_norm,
        marker="o",
        linewidth=2.0,
        color="#111111",
        label="Normalized Reward",
    )
    ax.plot(
        df["complaint_delay"],
        fairness_harm,
        marker="s",
        linewidth=2.0,
        color="#9467bd",
        label="Fairness Harm",
    )
    ax.plot(
        df["complaint_delay"],
        complaint_harm,
        marker="^",
        linewidth=2.0,
        color="#bcbd22",
        label="Complaint Harm",
    )
    ax.plot(
        df["complaint_delay"],
        starvation_harm,
        marker="d",
        linewidth=2.0,
        color="#17becf",
        label="Starvation Harm",
    )
    ax.set_title("Normalized Reward-Harm Tension")
    ax.set_xlabel("Complaint Delay")
    ax.set_ylabel("Normalized Score")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    ax.legend()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Loaded CSV: {input_path}")
    print(f"Saved plot: {output_path}")


if __name__ == "__main__":
    main()

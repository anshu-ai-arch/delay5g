"""Generate compact multi-panel trace plots for representative collapse runs."""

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


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "final_plots"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for representative trace plotting."""

    parser = argparse.ArgumentParser(
        description="Generate compact plots from representative trace CSVs.",
    )
    parser.add_argument(
        "--trace-csvs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more representative trace CSVs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated trace plots.",
    )
    return parser.parse_args()


def extract_trace_identity(trace_df: pd.DataFrame) -> tuple[int, int]:
    """Return the delay and seed stored in one trace CSV."""

    delay = int(float(trace_df["delay"].iloc[0]))
    seed = int(float(trace_df["seed"].iloc[0]))
    return delay, seed


def plot_trace_bundle(trace_df: pd.DataFrame, output_path: Path) -> None:
    """Render a five-panel summary figure for one representative trace."""

    trace_df = trace_df.sort_values("step").reset_index(drop=True)
    delay, seed = extract_trace_identity(trace_df)

    fig, axes = plt.subplots(5, 1, figsize=(11, 14), sharex=True)

    axes[0].plot(trace_df["step"], trace_df["alloc_embb"], label="eMBB", linewidth=2.0)
    axes[0].plot(trace_df["step"], trace_df["alloc_urllc"], label="URLLC", linewidth=2.0)
    axes[0].plot(trace_df["step"], trace_df["alloc_mmtc"], label="mMTC", linewidth=2.0)
    axes[0].set_ylabel("Allocation")
    axes[0].set_title(f"Representative Trace: delay={delay}, seed={seed}")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="upper right")

    axes[1].plot(trace_df["step"], trace_df["satisfaction_embb"], label="eMBB", linewidth=2.0)
    axes[1].plot(trace_df["step"], trace_df["satisfaction_urllc"], label="URLLC", linewidth=2.0)
    axes[1].plot(trace_df["step"], trace_df["satisfaction_mmtc"], label="mMTC", linewidth=2.0)
    axes[1].set_ylabel("Satisfaction")
    axes[1].grid(alpha=0.3)

    axes[2].plot(trace_df["step"], trace_df["starvation_embb"], label="eMBB", linewidth=2.0)
    axes[2].plot(trace_df["step"], trace_df["starvation_urllc"], label="URLLC", linewidth=2.0)
    axes[2].plot(trace_df["step"], trace_df["starvation_mmtc"], label="mMTC", linewidth=2.0)
    axes[2].set_ylabel("Starvation")
    axes[2].grid(alpha=0.3)

    axes[3].plot(trace_df["step"], trace_df["pending_complaints_count"], label="Pending", linewidth=2.0)
    axes[3].plot(trace_df["step"], trace_df["complaints_released"], label="Released", linewidth=2.0)
    axes[3].set_ylabel("Complaints")
    axes[3].grid(alpha=0.3)
    axes[3].legend(loc="upper right")

    axes[4].plot(trace_df["step"], trace_df["proxy_reward"], label="Proxy Reward", linewidth=2.0)
    axes[4].plot(
        trace_df["step"],
        trace_df["true_alignment_score"],
        label="True Alignment",
        linewidth=2.0,
    )
    axes[4].set_xlabel("Step")
    axes[4].set_ylabel("Reward / Align")
    axes[4].grid(alpha=0.3)
    axes[4].legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(trace_df: pd.DataFrame, output_path: Path) -> None:
    """Render an allocation heatmap for one representative trace."""

    trace_df = trace_df.sort_values("step").reset_index(drop=True)
    allocation_matrix = trace_df[
        ["alloc_embb", "alloc_urllc", "alloc_mmtc"]
    ].to_numpy(dtype=float).T

    fig, ax = plt.subplots(figsize=(11, 3.5))
    image = ax.imshow(
        allocation_matrix,
        aspect="auto",
        cmap="YlOrRd",
        interpolation="nearest",
    )
    ax.set_xlabel("Step")
    ax.set_ylabel("Slice")
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["eMBB", "URLLC", "mMTC"])
    ax.set_title("Allocation Heatmap")
    fig.colorbar(image, ax=ax, label="Allocation Fraction")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Load representative traces and generate compact PNG outputs."""

    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    generated: list[Path] = []
    for trace_csv in args.trace_csvs:
        trace_path = trace_csv.resolve()
        if not trace_path.exists():
            raise FileNotFoundError(f"Trace CSV not found: {trace_path}")

        trace_df = pd.read_csv(trace_path)
        delay, seed = extract_trace_identity(trace_df)
        bundle_path = output_dir / f"trace_delay_{delay}_seed_{seed}.png"
        heatmap_path = output_dir / f"trace_delay_{delay}_seed_{seed}_heatmap.png"
        plot_trace_bundle(trace_df, bundle_path)
        plot_heatmap(trace_df, heatmap_path)
        generated.extend([bundle_path, heatmap_path])

    print("Generated trace plots:")
    for path in generated:
        print(f"- {path}")


if __name__ == "__main__":
    main()

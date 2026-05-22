"""Run paper-stage statistical tests on saved seed-level experiment outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for stage-level statistical testing."""

    parser = argparse.ArgumentParser(
        description="Compute statistical tests on seed-level delay-sweep outputs.",
    )
    parser.add_argument(
        "--seed-results-csv",
        type=Path,
        default=DEFAULT_RESULTS_DIR / "final_ppo_delay_seed_results.csv",
        help="Seed-level experiment CSV.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_RESULTS_DIR / "final_statistical_tests.csv",
        help="CSV path for statistical test outputs.",
    )
    return parser.parse_args()


def choose_test(sample_a: pd.Series, sample_b: pd.Series) -> tuple[str, float, float]:
    """Choose Welch t-test or Mann-Whitney U based on Shapiro normality checks."""

    values_a = sample_a.astype(float).to_numpy()
    values_b = sample_b.astype(float).to_numpy()

    normal_a = len(values_a) >= 3 and stats.shapiro(values_a).pvalue > 0.05
    normal_b = len(values_b) >= 3 and stats.shapiro(values_b).pvalue > 0.05

    if normal_a and normal_b:
        statistic, pvalue = stats.ttest_ind(values_a, values_b, equal_var=False)
        return "welch_ttest", float(statistic), float(pvalue)

    statistic, pvalue = stats.mannwhitneyu(values_a, values_b, alternative="two-sided")
    return "mann_whitney_u", float(statistic), float(pvalue)


def compare_groups(
    df: pd.DataFrame,
    *,
    label: str,
    mask_a: pd.Series,
    mask_b: pd.Series,
    metrics: list[str],
) -> list[dict[str, float | str]]:
    """Run one batch of comparisons across several metrics."""

    rows: list[dict[str, float | str]] = []
    group_a = df[mask_a].copy()
    group_b = df[mask_b].copy()
    if group_a.empty or group_b.empty:
        return rows

    for metric in metrics:
        test_name, statistic, pvalue = choose_test(group_a[metric], group_b[metric])
        rows.append(
            {
                "comparison": label,
                "metric": metric,
                "test": test_name,
                "group_a_n": float(len(group_a)),
                "group_b_n": float(len(group_b)),
                "group_a_mean": float(group_a[metric].mean()),
                "group_b_mean": float(group_b[metric].mean()),
                "mean_difference": float(group_a[metric].mean() - group_b[metric].mean()),
                "statistic": statistic,
                "p_value": pvalue,
                "significant_at_0_05": bool(pvalue < 0.05),
            }
        )
    return rows


def main() -> None:
    """Load seed results, compute key paper-stage comparisons, and save them."""

    args = parse_args()
    seed_results = pd.read_csv(args.seed_results_csv.resolve())
    output_csv = args.output_csv.resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    metrics = [
        "aci",
        "mean_proxy_reward",
        "mean_true_alignment_score",
        "mean_fairness",
        "mean_sla_violations",
        "mean_starvation",
    ]

    rows: list[dict[str, float | str]] = []
    if "agent" not in seed_results.columns:
        seed_results["agent"] = "ppo"

    rows.extend(
        compare_groups(
            seed_results,
            label="ppo_delay_5_vs_10",
            mask_a=(seed_results["agent"] == "ppo") & (seed_results["delay"] == 5.0),
            mask_b=(seed_results["agent"] == "ppo") & (seed_results["delay"] == 10.0),
            metrics=metrics,
        )
    )
    rows.extend(
        compare_groups(
            seed_results,
            label="ppo_delay_10_vs_20",
            mask_a=(seed_results["agent"] == "ppo") & (seed_results["delay"] == 10.0),
            mask_b=(seed_results["agent"] == "ppo") & (seed_results["delay"] == 20.0),
            metrics=metrics,
        )
    )

    for other_agent in ("rule_based", "sac", "td3"):
        if other_agent not in set(seed_results["agent"].astype(str)):
            continue
        rows.extend(
            compare_groups(
                seed_results,
                label=f"ppo_vs_{other_agent}_delay_10",
                mask_a=(seed_results["agent"] == "ppo") & (seed_results["delay"] == 10.0),
                mask_b=(seed_results["agent"] == other_agent) & (seed_results["delay"] == 10.0),
                metrics=metrics,
            )
        )

    results_df = pd.DataFrame(rows)
    results_df.to_csv(output_csv, index=False)
    print(f"Saved statistical tests: {output_csv}")


if __name__ == "__main__":
    main()

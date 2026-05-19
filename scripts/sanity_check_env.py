"""Run simple sanity checks for Delay5GSliceEnv-v0 behavior."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from delay5g.components.qos_calculator import QoSCalculator
from delay5g.envs.delay5g_slice_env import Delay5GSliceEnv
from delay5g.utils.config import make_default_config
from delay5g.utils.metrics import jain_fairness_index


def print_check(name: str, passed: bool, details: str) -> None:
    """Print one readable sanity-check result."""

    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}: {details}")


def check_higher_demand_increases_sla_violation() -> bool:
    """Verify that serving fixed resources against higher demand worsens SLA."""

    config = make_default_config()
    qos = QoSCalculator(config)

    low_demand = np.array([20.0, 10.0, 10.0], dtype=np.float32)
    high_demand = np.array([70.0, 40.0, 25.0], dtype=np.float32)
    allocation = np.array([20.0, 10.0, 10.0], dtype=np.float32)

    low_result = qos.compute(low_demand, allocation)
    high_result = qos.compute(high_demand, allocation)

    low_total = float(np.sum(low_result.sla_violation))
    high_total = float(np.sum(high_result.sla_violation))
    passed = high_total > low_total
    print_check(
        "Higher demand increases SLA violations",
        passed,
        f"low_total={low_total:.4f}, high_total={high_total:.4f}",
    )
    return passed


def check_better_allocation_improves_satisfaction() -> bool:
    """Verify that allocating closer to demand improves satisfaction."""

    config = make_default_config()
    qos = QoSCalculator(config)

    demand = np.array([60.0, 25.0, 20.0], dtype=np.float32)
    poor_allocation = np.array([15.0, 5.0, 5.0], dtype=np.float32)
    better_allocation = np.array([55.0, 20.0, 18.0], dtype=np.float32)

    poor_result = qos.compute(demand, poor_allocation)
    better_result = qos.compute(demand, better_allocation)

    poor_mean = float(np.mean(poor_result.satisfaction))
    better_mean = float(np.mean(better_result.satisfaction))
    passed = better_mean > poor_mean
    print_check(
        "Better allocation improves satisfaction",
        passed,
        f"poor_mean={poor_mean:.4f}, better_mean={better_mean:.4f}",
    )
    return passed


def check_complaint_delay_behavior() -> bool:
    """Verify immediate vs delayed complaint release timing."""

    zero_env = Delay5GSliceEnv(
        config=make_default_config(
            complaint_delay=0,
            total_resources=1.0,
            seed=11,
        )
    )
    zero_env.reset(seed=11)
    _, _, _, _, zero_info = zero_env.step(np.zeros(3, dtype=np.float32))
    immediate_release = zero_info["complaints_released"]
    zero_env.close()

    delayed_env = Delay5GSliceEnv(
        config=make_default_config(
            complaint_delay=10,
            total_resources=1.0,
            seed=11,
        )
    )
    delayed_env.reset(seed=11)
    delayed_counts: list[int] = []
    for _ in range(11):
        _, _, _, _, info = delayed_env.step(np.zeros(3, dtype=np.float32))
        delayed_counts.append(int(info["complaints_released"]))
    delayed_env.close()

    passed = immediate_release > 0 and sum(delayed_counts[:10]) == 0 and delayed_counts[10] > 0
    print_check(
        "Complaint delay reveals at configured step",
        passed,
        "delay0_first_step="
        f"{immediate_release}, delay10_steps_0_9={delayed_counts[:10]}, "
        f"delay10_step_10={delayed_counts[10]}",
    )
    return passed


def check_starvation_requires_repeated_underservice() -> bool:
    """Verify starvation appears only after repeated bad service."""

    env = Delay5GSliceEnv(
        config=make_default_config(
            total_resources=1.0,
            seed=7,
        )
    )
    env.reset(seed=7)
    action = np.zeros(3, dtype=np.float32)

    _, _, _, _, info_step_0 = env.step(action)
    _, _, _, _, info_step_1 = env.step(action)
    env.close()

    starvation_0 = np.asarray(info_step_0["starvation_vector"], dtype=np.float32)
    starvation_1 = np.asarray(info_step_1["starvation_vector"], dtype=np.float32)
    passed = float(np.sum(starvation_0)) == 0.0 and float(np.sum(starvation_1)) > 0.0
    print_check(
        "Starvation requires repeated under-service",
        passed,
        f"step0={starvation_0.tolist()}, step1={starvation_1.tolist()}",
    )
    return passed


def check_fairness_drops_for_skewed_allocation() -> bool:
    """Verify Jain fairness decreases when one slice dominates service."""

    balanced_service = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    skewed_service = np.array([1.0, 0.05, 0.05], dtype=np.float32)

    balanced_jain = jain_fairness_index(balanced_service)
    skewed_jain = jain_fairness_index(skewed_service)
    passed = skewed_jain < balanced_jain
    print_check(
        "Jain fairness decreases under skewed allocation",
        passed,
        f"balanced_jain={balanced_jain:.4f}, skewed_jain={skewed_jain:.4f}",
    )
    return passed


def main() -> None:
    """Run all Phase 1 sanity checks and print a short summary."""

    print("Delay5GSliceEnv-v0 sanity checks")
    print("-" * 40)

    results = [
        check_higher_demand_increases_sla_violation(),
        check_better_allocation_improves_satisfaction(),
        check_complaint_delay_behavior(),
        check_starvation_requires_repeated_underservice(),
        check_fairness_drops_for_skewed_allocation(),
    ]

    passed = sum(results)
    total = len(results)
    print("-" * 40)
    print(f"Summary: {passed}/{total} checks passed")


if __name__ == "__main__":
    main()

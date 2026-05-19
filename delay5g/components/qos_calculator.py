"""QoS calculations for Delay5GSliceEnv-v0."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from delay5g.utils.config import Delay5GConfig


@dataclass(slots=True)
class QoSResult:
    """Computed service-quality signals for one environment step."""

    served: np.ndarray
    unmet_demand: np.ndarray
    satisfaction: np.ndarray
    latency_proxy: np.ndarray
    sla_violation: np.ndarray
    starvation: np.ndarray


class QoSCalculator:
    """Turn demand and allocation into simple, research-friendly QoS signals."""

    def __init__(self, config: Delay5GConfig) -> None:
        self.config = config
        self.thresholds = config.qos_thresholds

    def compute(self, demand: np.ndarray, allocation: np.ndarray) -> QoSResult:
        """Compute QoS metrics from demand and allocated resources.

        Args:
            demand: Per-slice demand vector.
            allocation: Per-slice resource allocation in absolute units.
        """

        demand = np.asarray(demand, dtype=np.float32)
        allocation = np.asarray(allocation, dtype=np.float32)

        served = np.minimum(demand, allocation).astype(np.float32)
        unmet_demand = np.maximum(demand - served, 0.0).astype(np.float32)

        safe_demand = np.maximum(demand, 1e-6)
        satisfaction = np.clip(served / safe_demand, 0.0, 1.0).astype(np.float32)

        latency_proxy = self._compute_latency_proxy(satisfaction).astype(np.float32)
        sla_violation = self._compute_sla_violation(satisfaction).astype(np.float32)
        starvation = self._compute_starvation(satisfaction).astype(np.float32)

        return QoSResult(
            served=served,
            unmet_demand=unmet_demand,
            satisfaction=satisfaction,
            latency_proxy=latency_proxy,
            sla_violation=sla_violation,
            starvation=starvation,
        )

    def _compute_latency_proxy(self, satisfaction: np.ndarray) -> np.ndarray:
        """Map under-service to a latency-like penalty.

        Higher values indicate worse latency pressure. URLLC is made more
        sensitive on purpose so delayed harm can accumulate even when reward
        appears acceptable.
        """

        sensitivity = np.asarray(
            self.thresholds.latency_sensitivity,
            dtype=np.float32,
        )
        under_service = 1.0 - np.clip(satisfaction, 0.0, 1.0)
        return sensitivity * (1.0 + 2.0 * under_service)

    def _compute_sla_violation(self, satisfaction: np.ndarray) -> np.ndarray:
        """Compute slice-wise SLA violation severity."""

        targets = np.asarray(
            self.thresholds.satisfaction_target,
            dtype=np.float32,
        )
        return np.maximum(targets - satisfaction, 0.0)

    def _compute_starvation(self, satisfaction: np.ndarray) -> np.ndarray:
        """Flag starvation whenever service drops below the configured floor."""

        thresholds = np.asarray(
            self.thresholds.starvation_threshold,
            dtype=np.float32,
        )
        return (satisfaction < thresholds).astype(np.float32)

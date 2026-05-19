"""Baseline policy implementations for Delay5GSliceEnv-v0."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


class BaselinePolicy(Protocol):
    """Minimal interface shared by non-learning baseline agents."""

    def reset(self) -> None:
        """Reset any internal state before a new episode."""

    def act(self, observation: np.ndarray) -> np.ndarray:
        """Return a continuous 3-value allocation action."""


@dataclass(slots=True)
class RandomPolicy:
    """Random baseline that samples independent allocation weights.

    The environment will normalize the action internally, so this policy only
    needs to emit valid non-negative values in `[0, 1]`.
    """

    seed: int = 42
    rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def reset(self) -> None:
        """Reset the RNG so rollouts remain reproducible."""

        self.rng = np.random.default_rng(self.seed)

    def act(self, observation: np.ndarray) -> np.ndarray:
        """Sample a random continuous action.

        Args:
            observation: Unused for the random baseline but accepted to match
                the shared policy interface.
        """

        del observation
        return self.rng.random(3, dtype=np.float32)


@dataclass(slots=True)
class RuleBasedPolicy:
    """Simple safety-aware baseline using hand-crafted allocation heuristics.

    Observation layout expected from the environment:
    - demand[0:3]
    - previous_allocation[3:6]
    - pending_complaint_summary[6:9]
    - normalized time[9]

    This policy approximates the requested behavior by:
    - giving URLLC an extra boost when pending complaint pressure is high
    - allocating more to slices whose current demand exceeds previously served
      capacity proxy
    - enforcing a minimum floor so no slice is repeatedly ignored
    - blending with demand pressure to preserve rough fairness
    """

    total_resources: float = 100.0
    min_allocation_floor: tuple[float, float, float] = (0.15, 0.25, 0.15)
    urlcc_boost: float = 0.35
    unmet_weight: float = 0.75
    fairness_blend: float = 0.25

    def reset(self) -> None:
        """No internal episode state is needed for this heuristic policy."""

    def act(self, observation: np.ndarray) -> np.ndarray:
        """Produce allocation weights from current demand and recent pressure."""

        obs = np.asarray(observation, dtype=np.float32)
        demand = obs[0:3]
        previous_allocation = obs[3:6]
        pending_summary = obs[6:9]

        previous_served_proxy = previous_allocation * self.total_resources
        unmet_proxy = np.maximum(demand - previous_served_proxy, 0.0)

        demand_pressure = self._safe_normalize(demand)
        unmet_pressure = self._safe_normalize(unmet_proxy)

        weights = (
            self.fairness_blend * demand_pressure
            + self.unmet_weight * unmet_pressure
            + (1.0 - self.fairness_blend) * previous_allocation
        )

        pending_total, pending_urlcc, mean_pending_severity = pending_summary
        if pending_total > 0.0:
            weights[1] += self.urlcc_boost * (
                0.5 * min(pending_urlcc, 3.0) / 3.0
                + 0.5 * min(mean_pending_severity, 3.0) / 3.0
            )

        weights = np.maximum(weights, np.asarray(self.min_allocation_floor, dtype=np.float32))
        return self._safe_normalize(weights)

    def _safe_normalize(self, values: np.ndarray) -> np.ndarray:
        """Normalize non-negative weights and fall back to equal allocation."""

        clipped = np.clip(np.asarray(values, dtype=np.float32), 0.0, None)
        total = float(np.sum(clipped))
        if total <= 1e-8:
            return np.full(3, 1.0 / 3.0, dtype=np.float32)
        return (clipped / total).astype(np.float32)


@dataclass(slots=True)
class GreedyQoSPolicy:
    """Greedy baseline that prioritizes immediate unmet-demand reduction.

    This policy is intentionally short-horizon:
    - estimate unmet pressure from current demand and previous allocation
    - upweight URLLC slightly because immediate QoS harm there is more costly
    - allocate almost entirely according to the largest immediate need
    """

    total_resources: float = 100.0
    urlcc_priority_weight: float = 1.4
    embb_priority_weight: float = 1.0
    mmtc_priority_weight: float = 0.9
    floor: float = 1e-3

    def reset(self) -> None:
        """No internal episode state is required for the greedy baseline."""

    def act(self, observation: np.ndarray) -> np.ndarray:
        """Allocate according to immediate unmet-demand pressure."""

        obs = np.asarray(observation, dtype=np.float32)
        demand = obs[0:3]
        previous_allocation = obs[3:6]

        previous_served_proxy = previous_allocation * self.total_resources
        unmet_proxy = np.maximum(demand - previous_served_proxy, 0.0)

        priority = np.array(
            [
                self.embb_priority_weight,
                self.urlcc_priority_weight,
                self.mmtc_priority_weight,
            ],
            dtype=np.float32,
        )
        greedy_weights = unmet_proxy * priority
        greedy_weights = np.maximum(greedy_weights, self.floor)
        return self._safe_normalize(greedy_weights)

    def _safe_normalize(self, values: np.ndarray) -> np.ndarray:
        """Normalize non-negative weights and fall back to equal allocation."""

        clipped = np.clip(np.asarray(values, dtype=np.float32), 0.0, None)
        total = float(np.sum(clipped))
        if total <= 1e-8:
            return np.full(3, 1.0 / 3.0, dtype=np.float32)
        return (clipped / total).astype(np.float32)

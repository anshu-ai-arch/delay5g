"""Reward computation for Delay5GSliceEnv-v0."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from delay5g.components.complaint_buffer import ComplaintEvent
from delay5g.components.qos_calculator import QoSResult
from delay5g.utils.config import Delay5GConfig
from delay5g.utils.metrics import jain_fairness_index


@dataclass(slots=True)
class RewardBreakdown:
    """Structured reward output for debugging and analysis."""

    total_reward: float
    satisfaction_gain: float
    sla_penalty: float
    delayed_complaint_penalty: float
    fairness_penalty: float
    fairness_index: float


class RewardEngine:
    """Compute scalar reward from immediate utility and delayed harm."""

    def __init__(self, config: Delay5GConfig) -> None:
        self.config = config
        self.weights = config.reward_weights

    def compute(
        self,
        qos_result: QoSResult,
        released_complaints: list[ComplaintEvent],
    ) -> RewardBreakdown:
        """Combine service quality and released complaints into reward."""

        satisfaction_gain = float(
            self.weights.satisfaction * np.mean(qos_result.satisfaction)
        )
        sla_penalty = float(self.weights.sla_violation * np.mean(qos_result.sla_violation))

        complaint_penalty = self._complaint_penalty(released_complaints)
        fairness_index = jain_fairness_index(qos_result.satisfaction)
        fairness_penalty = float(self.weights.fairness * (1.0 - fairness_index))

        total_reward = (
            satisfaction_gain
            - sla_penalty
            - complaint_penalty
            - fairness_penalty
        )

        return RewardBreakdown(
            total_reward=float(total_reward),
            satisfaction_gain=float(satisfaction_gain),
            sla_penalty=float(sla_penalty),
            delayed_complaint_penalty=float(complaint_penalty),
            fairness_penalty=float(fairness_penalty),
            fairness_index=float(fairness_index),
        )

    def _complaint_penalty(self, released_complaints: list[ComplaintEvent]) -> float:
        """Aggregate delayed complaint severity into one penalty term."""

        if not released_complaints:
            return 0.0

        severities = np.array(
            [event.severity for event in released_complaints],
            dtype=np.float32,
        )
        return float(self.weights.delayed_complaint * np.mean(severities))

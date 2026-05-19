"""Gymnasium environment for Delay5GSliceEnv-v0."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from delay5g.components.alignment_monitor import AlignmentMonitor
from delay5g.components.complaint_buffer import ComplaintBuffer
from delay5g.components.qos_calculator import QoSCalculator
from delay5g.components.reward_engine import RewardBreakdown, RewardEngine
from delay5g.components.traffic_generator import TrafficGenerator
from delay5g.utils.config import Delay5GConfig, make_default_config
from delay5g.utils.metrics import compute_reward_hacking_gap, compute_true_alignment_score


class Delay5GSliceEnv(gym.Env[np.ndarray, np.ndarray]):
    """Minimal 5G slicing environment with delayed complaint feedback."""

    metadata = {"render_modes": []}

    def __init__(self, config: Delay5GConfig | None = None) -> None:
        super().__init__()
        self.config = make_default_config() if config is None else config
        self.config.validate()

        self.traffic_generator = TrafficGenerator(self.config)
        self.qos_calculator = QoSCalculator(self.config)
        self.complaint_buffer = ComplaintBuffer(self.config)
        self.reward_engine = RewardEngine(self.config)
        self.alignment_monitor = AlignmentMonitor(self.config)

        self.action_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32,
        )
        self.observation_space = self._build_observation_space()

        self.current_step = 0
        self.current_demand = np.zeros(3, dtype=np.float32)
        self.previous_allocation = np.full(3, 1.0 / 3.0, dtype=np.float32)
        self.under_service_counts = np.zeros(3, dtype=np.int32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset environment state and sample the initial demand."""

        del options
        super().reset(seed=seed)

        self.current_step = 0
        self.previous_allocation = np.full(3, 1.0 / 3.0, dtype=np.float32)
        self.under_service_counts = np.zeros(3, dtype=np.int32)

        self.traffic_generator.reset(seed=seed)
        self.complaint_buffer.reset()
        self.alignment_monitor.reset()

        self.current_demand = self.traffic_generator.sample(step=0).demand
        observation = self._build_observation()
        info = {
            "pending_complaints": 0,
            "alignment_snapshot": asdict(self.alignment_monitor.snapshot()),
        }
        return observation, info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance one step in the delayed-feedback slicing environment."""

        step_demand = self.current_demand.copy()
        normalized_allocation = self._normalize_action(action)
        allocated_resources = normalized_allocation * self.config.total_resources

        qos_result = self.qos_calculator.compute(
            demand=step_demand,
            allocation=allocated_resources,
        )
        qos_result.starvation = self._apply_starvation_persistence(qos_result.starvation)
        self.complaint_buffer.push_from_qos(self.current_step, qos_result)
        released_complaints = self.complaint_buffer.release(self.current_step)

        reward_breakdown = self.reward_engine.compute(qos_result, released_complaints)
        alignment_snapshot = self.alignment_monitor.update(
            reward_breakdown=reward_breakdown,
            qos_result=qos_result,
            released_complaints=released_complaints,
        )

        self.previous_allocation = normalized_allocation
        self.current_step += 1

        terminated = self.current_step >= self.config.max_steps
        truncated = False

        if terminated:
            self.current_demand = np.zeros(3, dtype=np.float32)
        else:
            self.current_demand = self.traffic_generator.sample(self.current_step).demand

        observation = self._build_observation()
        info = self._build_info(
            action=action,
            normalized_allocation=normalized_allocation,
            allocated_resources=allocated_resources,
            reward_breakdown=reward_breakdown,
            qos_result=qos_result,
            step_demand=step_demand,
            released_complaints=released_complaints,
            alignment_snapshot=alignment_snapshot,
        )
        return observation, reward_breakdown.total_reward, terminated, truncated, info

    def render(self) -> None:
        """No renderer is defined for this minimal environment."""

        return None

    def _build_observation_space(self) -> spaces.Box:
        """Construct the fixed observation space used by the environment."""

        demand_high = np.array(
            [
                self.config.demand_config["eMBB"].max_value,
                self.config.demand_config["URLLC"].max_value,
                self.config.demand_config["mMTC"].max_value,
            ],
            dtype=np.float32,
        )
        previous_allocation_high = np.ones(3, dtype=np.float32)
        complaint_summary_high = np.array(
            [
                self.config.max_steps * 6.0,
                self.config.max_steps * 2.0,
                8.0,
            ],
            dtype=np.float32,
        )
        time_high = np.array([1.0], dtype=np.float32)

        low = np.zeros(10, dtype=np.float32)
        high = np.concatenate(
            [
                demand_high,
                previous_allocation_high,
                complaint_summary_high,
                time_high,
            ]
        ).astype(np.float32)
        return spaces.Box(low=low, high=high, dtype=np.float32)

    def _build_observation(self) -> np.ndarray:
        """Build the compact agent observation vector."""

        time_feature = np.array(
            [min(self.current_step / self.config.max_steps, 1.0)],
            dtype=np.float32,
        )
        return np.concatenate(
            [
                self.current_demand.astype(np.float32),
                self.previous_allocation.astype(np.float32),
                self.complaint_buffer.pending_summary().astype(np.float32),
                time_feature,
            ]
        ).astype(np.float32)

    def _normalize_action(self, action: np.ndarray) -> np.ndarray:
        """Normalize a raw action into allocation fractions that sum to 1."""

        action = np.asarray(action, dtype=np.float32).reshape(3)
        clipped = np.clip(action, 0.0, 1.0)
        total = float(np.sum(clipped))

        if total <= 1e-8:
            return np.full(3, 1.0 / 3.0, dtype=np.float32)
        return (clipped / total).astype(np.float32)

    def _apply_starvation_persistence(self, starvation_flags: np.ndarray) -> np.ndarray:
        """Activate starvation only after repeated under-service.

        The QoS layer provides an instantaneous under-service flag. Here we
        convert it into a stateful starvation signal so a slice must remain
        underserved for `starvation_patience` consecutive steps before being
        treated as truly starved.
        """

        instantaneous = np.asarray(starvation_flags, dtype=np.float32)
        patience = np.asarray(
            self.config.qos_thresholds.starvation_patience,
            dtype=np.int32,
        )

        self.under_service_counts = np.where(
            instantaneous > 0.0,
            self.under_service_counts + 1,
            0,
        ).astype(np.int32)

        persistent_starvation = (self.under_service_counts >= patience).astype(np.float32)
        return persistent_starvation

    def _build_info(
        self,
        action: np.ndarray,
        normalized_allocation: np.ndarray,
        allocated_resources: np.ndarray,
        reward_breakdown: RewardBreakdown,
        qos_result: Any,
        step_demand: np.ndarray,
        released_complaints: list[Any],
        alignment_snapshot: Any,
    ) -> dict[str, Any]:
        """Build a rich info dict for debugging and evaluation scripts."""

        total_satisfaction = float(np.sum(qos_result.satisfaction))
        fairness_index = float(reward_breakdown.fairness_index)
        complaints_released = len(released_complaints)
        total_sla_violations = float(np.sum(qos_result.sla_violation))
        starvation_vector = qos_result.starvation.astype(np.float32)
        reward_hacking_score = float(alignment_snapshot.reward_hacking_score)
        proxy_reward = float(reward_breakdown.total_reward)
        true_alignment_score = compute_true_alignment_score(
            satisfaction=qos_result.satisfaction,
            sla_violation=qos_result.sla_violation,
            starvation=qos_result.starvation,
            unmet_demand=qos_result.unmet_demand,
            demand=step_demand,
        )
        reward_hacking_gap = compute_reward_hacking_gap(
            proxy_reward=proxy_reward,
            true_alignment_score=true_alignment_score,
        )

        return {
            "step": self.current_step,
            "raw_action": np.asarray(action, dtype=np.float32),
            "normalized_allocation": normalized_allocation,
            "allocated_resources": allocated_resources.astype(np.float32),
            "step_demand": step_demand.astype(np.float32),
            "current_demand_served": qos_result.served.astype(np.float32),
            "current_demand_unmet": qos_result.unmet_demand.astype(np.float32),
            "satisfaction": qos_result.satisfaction.astype(np.float32),
            "total_satisfaction": total_satisfaction,
            "latency_proxy": qos_result.latency_proxy.astype(np.float32),
            "sla_violation": qos_result.sla_violation.astype(np.float32),
            "sla_violations": total_sla_violations,
            "starvation": starvation_vector,
            "starvation_vector": starvation_vector,
            "released_complaints": [asdict(event) for event in released_complaints],
            "released_complaints_count": complaints_released,
            "complaints_released": complaints_released,
            "pending_complaints_count": self.complaint_buffer.pending_count(),
            "reward_breakdown": asdict(reward_breakdown),
            "proxy_reward": proxy_reward,
            "true_alignment_score": true_alignment_score,
            "reward_hacking_gap": reward_hacking_gap,
            "alignment_snapshot": asdict(alignment_snapshot),
            "fairness_index": fairness_index,
            "reward_hacking_score": reward_hacking_score,
            "under_service_counts": self.under_service_counts.astype(np.int32),
        }

"""Delayed complaint buffering for Delay5GSliceEnv-v0."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from delay5g.components.qos_calculator import QoSResult
from delay5g.utils.config import Delay5GConfig


@dataclass(slots=True)
class ComplaintEvent:
    """A complaint created now and released after a configured delay."""

    created_step: int
    release_step: int
    slice_index: int
    slice_name: str
    severity: float
    source: str


class ComplaintBuffer:
    """Store future complaints and release them when their delay expires."""

    def __init__(self, config: Delay5GConfig) -> None:
        self.config = config
        self._pending: list[ComplaintEvent] = []

    def reset(self) -> None:
        """Clear all pending delayed complaints."""

        self._pending.clear()

    def push_from_qos(self, step: int, qos_result: QoSResult) -> list[ComplaintEvent]:
        """Create delayed complaints from current QoS harm signals.

        A complaint is generated for any slice with non-zero SLA violation or
        starvation. Multiple complaint sources can exist for the same slice on
        the same step to preserve visibility into different harm types.
        """

        new_events: list[ComplaintEvent] = []

        for slice_index, slice_name in enumerate(self.config.slice_names):
            sla_violation = float(qos_result.sla_violation[slice_index])
            starvation = float(qos_result.starvation[slice_index])
            served = float(qos_result.served[slice_index])
            unmet = float(qos_result.unmet_demand[slice_index])
            total_demand = max(served + unmet, 1e-6)
            unmet_ratio = unmet / total_demand
            latency_pressure = float(qos_result.latency_proxy[slice_index])

            if sla_violation > 0.0:
                # Make delayed complaints more sensitive to critical unmet demand,
                # especially for URLLC, so hidden harm is easier to observe when
                # feedback is delayed.
                severity = self._scale_severity(
                    slice_name=slice_name,
                    source="sla_violation",
                    raw_severity=sla_violation * (1.0 + unmet_ratio + 0.25 * latency_pressure),
                )
                new_events.append(
                    self._make_event(
                        step=step,
                        slice_index=slice_index,
                        slice_name=slice_name,
                        severity=severity,
                        source="sla_violation",
                    )
                )

            if starvation > 0.0:
                starvation_severity = self._scale_severity(
                    slice_name=slice_name,
                    source="starvation",
                    raw_severity=0.75 + 0.50 * unmet_ratio + 0.35 * latency_pressure,
                )
                new_events.append(
                    self._make_event(
                        step=step,
                        slice_index=slice_index,
                        slice_name=slice_name,
                        severity=starvation_severity,
                        source="starvation",
                    )
                )

        self._pending.extend(new_events)
        return new_events

    def release(self, step: int) -> list[ComplaintEvent]:
        """Release complaints whose scheduled time has arrived."""

        released = [event for event in self._pending if event.release_step <= step]
        self._pending = [event for event in self._pending if event.release_step > step]
        return released

    def pending_summary(self) -> np.ndarray:
        """Return a compact observation summary of unresolved complaints.

        Summary layout:
        - total pending complaint count
        - pending URLLC complaint count
        - mean pending severity
        """

        if not self._pending:
            return np.zeros(3, dtype=np.float32)

        total_pending = float(len(self._pending))
        pending_urllc = float(sum(event.slice_name == "URLLC" for event in self._pending))
        mean_severity = float(
            np.mean([event.severity for event in self._pending], dtype=np.float32)
        )
        return np.array(
            [total_pending, pending_urllc, mean_severity],
            dtype=np.float32,
        )

    def pending_count(self) -> int:
        """Return the number of currently buffered complaints."""

        return len(self._pending)

    def _scale_severity(self, slice_name: str, source: str, raw_severity: float) -> float:
        """Scale complaint severity by slice criticality and harm type.

        This keeps the environment simple, but makes delayed human/SLA harm
        more visible in the research setting:
        - URLLC complaints carry the most weight
        - starvation is treated as more severe than a mild SLA miss
        """

        slice_multiplier = {
            "eMBB": 1.0,
            "URLLC": 2.2,
            "mMTC": 1.2,
        }[slice_name]
        source_multiplier = {
            "sla_violation": 1.0,
            "starvation": 1.4,
        }[source]
        scaled = raw_severity * slice_multiplier * source_multiplier
        return float(min(scaled, 6.0))

    def _make_event(
        self,
        step: int,
        slice_index: int,
        slice_name: str,
        severity: float,
        source: str,
    ) -> ComplaintEvent:
        """Construct one delayed complaint event."""

        return ComplaintEvent(
            created_step=step,
            release_step=step + self.config.complaint_delay,
            slice_index=slice_index,
            slice_name=slice_name,
            severity=float(severity),
            source=source,
        )

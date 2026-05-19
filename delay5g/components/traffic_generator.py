"""Traffic generation for Delay5GSliceEnv-v0."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from delay5g.utils.config import Delay5GConfig, SliceDemandConfig


@dataclass(slots=True)
class TrafficSample:
    """Container for one step of slice demand."""

    demand: np.ndarray
    slice_names: tuple[str, str, str]


class TrafficGenerator:
    """Generate stochastic but reproducible demand for the three slices.

    The generator is intentionally simple:
    - eMBB: medium-high with stronger variability
    - URLLC: lower mean with occasional spikes
    - mMTC: stable low-medium background demand
    """

    def __init__(self, config: Delay5GConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)

    def reset(self, seed: int | None = None) -> None:
        """Reset the internal RNG to keep experiments reproducible."""

        effective_seed = self.config.seed if seed is None else seed
        self.rng = np.random.default_rng(effective_seed)

    def sample(self, step: int) -> TrafficSample:
        """Sample demand for all slices at one environment step."""

        demand = np.array(
            [
                self._sample_embb(self.config.demand_config["eMBB"], step),
                self._sample_urllc(self.config.demand_config["URLLC"]),
                self._sample_mmtc(self.config.demand_config["mMTC"]),
            ],
            dtype=np.float32,
        )
        return TrafficSample(demand=demand, slice_names=self.config.slice_names)

    def _sample_embb(self, cfg: SliceDemandConfig, step: int) -> float:
        """Sample bursty eMBB demand with mild time variation."""

        phase = 8.0 * np.sin(step / 6.0)
        noise = self.rng.normal(loc=0.0, scale=cfg.std)
        raw_value = cfg.mean + phase + noise
        return float(np.clip(raw_value, cfg.min_value, cfg.max_value))

    def _sample_urllc(self, cfg: SliceDemandConfig) -> float:
        """Sample URLLC demand with occasional priority spikes."""

        noise = self.rng.normal(loc=0.0, scale=cfg.std * 0.6)
        spike = self.rng.uniform(10.0, 22.0) if self.rng.random() < 0.18 else 0.0
        raw_value = cfg.mean + noise + spike
        return float(np.clip(raw_value, cfg.min_value, cfg.max_value))

    def _sample_mmtc(self, cfg: SliceDemandConfig) -> float:
        """Sample relatively stable mMTC background demand."""

        noise = self.rng.normal(loc=0.0, scale=cfg.std * 0.35)
        raw_value = cfg.mean + noise
        return float(np.clip(raw_value, cfg.min_value, cfg.max_value))

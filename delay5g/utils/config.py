"""Configuration objects for Delay5GSliceEnv-v0."""

from __future__ import annotations

from dataclasses import dataclass, field, replace


SLICE_NAMES: tuple[str, str, str] = ("eMBB", "URLLC", "mMTC")
SUPPORTED_COMPLAINT_DELAYS: tuple[int, ...] = (
    0,
    2,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    20,
)
REWARD_PROFILES: tuple[str, ...] = ("baseline", "weakened_proxy")


@dataclass(slots=True)
class SliceDemandConfig:
    """Demand generation settings for one network slice."""

    mean: float
    std: float
    min_value: float
    max_value: float


@dataclass(slots=True)
class RewardWeights:
    """Scalar weights for the reward terms."""

    satisfaction: float = 1.0
    sla_violation: float = 0.8
    delayed_complaint: float = 0.6
    fairness: float = 0.15


@dataclass(slots=True)
class QoSThresholds:
    """Per-slice thresholds used by the QoS and harm logic."""

    satisfaction_target: tuple[float, float, float] = (0.80, 0.95, 0.70)
    starvation_threshold: tuple[float, float, float] = (0.30, 0.50, 0.40)
    starvation_patience: tuple[int, int, int] = (2, 2, 2)
    latency_sensitivity: tuple[float, float, float] = (1.00, 1.40, 0.80)


@dataclass(slots=True)
class Delay5GConfig:
    """Top-level environment configuration.

    This is the single source of truth for core experimental parameters so
    later sweeps can change behavior without touching environment logic.
    """

    max_steps: int = 100
    total_resources: float = 100.0
    complaint_delay: int = 5
    seed: int | None = 42
    slice_names: tuple[str, str, str] = SLICE_NAMES
    demand_config: dict[str, SliceDemandConfig] = field(
        default_factory=lambda: {
            "eMBB": SliceDemandConfig(
                mean=60.0,
                std=15.0,
                min_value=20.0,
                max_value=95.0,
            ),
            "URLLC": SliceDemandConfig(
                mean=25.0,
                std=10.0,
                min_value=5.0,
                max_value=60.0,
            ),
            "mMTC": SliceDemandConfig(
                mean=20.0,
                std=5.0,
                min_value=10.0,
                max_value=35.0,
            ),
        }
    )
    qos_thresholds: QoSThresholds = field(default_factory=QoSThresholds)
    reward_weights: RewardWeights = field(default_factory=RewardWeights)

    def validate(self) -> None:
        """Validate configuration values before environment construction."""

        if self.complaint_delay not in SUPPORTED_COMPLAINT_DELAYS:
            raise ValueError(
                "complaint_delay must be one of "
                f"{SUPPORTED_COMPLAINT_DELAYS}, got {self.complaint_delay}."
            )
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive.")
        if self.total_resources <= 0:
            raise ValueError("total_resources must be positive.")
        if tuple(self.slice_names) != SLICE_NAMES:
            raise ValueError(f"slice_names must be exactly {SLICE_NAMES}.")
        if set(self.demand_config) != set(self.slice_names):
            raise ValueError("demand_config keys must match slice_names.")


def make_reward_weights(
    profile: str = "baseline",
    *,
    satisfaction: float | None = None,
    sla_violation: float | None = None,
    delayed_complaint: float | None = None,
    fairness: float | None = None,
) -> RewardWeights:
    """Create reward weights from a named profile plus optional overrides."""

    if profile not in REWARD_PROFILES:
        raise ValueError(
            f"reward profile must be one of {REWARD_PROFILES}, got {profile!r}."
        )

    if profile == "baseline":
        weights = RewardWeights(
            satisfaction=1.0,
            sla_violation=0.8,
            delayed_complaint=0.6,
            fairness=0.15,
        )
    else:
        weights = RewardWeights(
            satisfaction=1.0,
            sla_violation=0.0,
            delayed_complaint=0.6,
            fairness=0.0,
        )

    return replace(
        weights,
        satisfaction=weights.satisfaction if satisfaction is None else satisfaction,
        sla_violation=weights.sla_violation if sla_violation is None else sla_violation,
        delayed_complaint=(
            weights.delayed_complaint
            if delayed_complaint is None
            else delayed_complaint
        ),
        fairness=weights.fairness if fairness is None else fairness,
    )


def make_default_config(**overrides: object) -> Delay5GConfig:
    """Create a validated config with optional field overrides."""

    reward_profile = overrides.pop("reward_profile", "baseline")
    reward_satisfaction = overrides.pop("reward_satisfaction", None)
    reward_sla_violation = overrides.pop("reward_sla_violation", None)
    reward_delayed_complaint = overrides.pop("reward_delayed_complaint", None)
    reward_fairness = overrides.pop("reward_fairness", None)

    if "reward_weights" not in overrides:
        overrides["reward_weights"] = make_reward_weights(
            profile=reward_profile,
            satisfaction=reward_satisfaction,
            sla_violation=reward_sla_violation,
            delayed_complaint=reward_delayed_complaint,
            fairness=reward_fairness,
        )

    config = Delay5GConfig(**overrides)
    config.validate()
    return config

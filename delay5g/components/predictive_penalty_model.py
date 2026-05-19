"""Predictive penalty model for DAAC-lite future-harm estimation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass(slots=True)
class PredictivePenaltyTrainingSummary:
    """Small training summary for the DAAC predictive penalty model."""

    num_samples: int
    epochs: int
    learning_rate: float
    batch_size: int
    final_mse_loss: float


def build_slice_penalty_feature(
    demand: np.ndarray,
    served: np.ndarray,
    unmet_demand: np.ndarray,
    latency_proxy: np.ndarray,
    sla_violation: np.ndarray,
    starvation: np.ndarray,
    previous_allocation: np.ndarray,
    slice_index: int,
) -> np.ndarray:
    """Build one per-slice DAAC feature vector.

    The feature layout follows the Phase 7 requirement closely:
    demand, served demand, unmet demand, latency proxy, SLA violation,
    starvation, previous allocation, and slice type.

    We keep all three-slice context, then append a one-hot slice identity.
    This lets the predictor estimate future penalty for one slice while still
    seeing the full network state around it.
    """

    demand = np.asarray(demand, dtype=np.float32).reshape(3)
    served = np.asarray(served, dtype=np.float32).reshape(3)
    unmet_demand = np.asarray(unmet_demand, dtype=np.float32).reshape(3)
    latency_proxy = np.asarray(latency_proxy, dtype=np.float32).reshape(3)
    sla_violation = np.asarray(sla_violation, dtype=np.float32).reshape(3)
    starvation = np.asarray(starvation, dtype=np.float32).reshape(3)
    previous_allocation = np.asarray(previous_allocation, dtype=np.float32).reshape(3)

    if slice_index not in (0, 1, 2):
        raise ValueError(f"slice_index must be 0, 1, or 2, got {slice_index}.")

    slice_type = np.zeros(3, dtype=np.float32)
    slice_type[slice_index] = 1.0

    return np.concatenate(
        [
            demand,
            served,
            unmet_demand,
            latency_proxy,
            sla_violation,
            starvation,
            previous_allocation,
            slice_type,
        ]
    ).astype(np.float32)


def build_step_penalty_features(
    demand: np.ndarray,
    served: np.ndarray,
    unmet_demand: np.ndarray,
    latency_proxy: np.ndarray,
    sla_violation: np.ndarray,
    starvation: np.ndarray,
    previous_allocation: np.ndarray,
) -> np.ndarray:
    """Build the three per-slice feature vectors for one environment step."""

    return np.stack(
        [
            build_slice_penalty_feature(
                demand=demand,
                served=served,
                unmet_demand=unmet_demand,
                latency_proxy=latency_proxy,
                sla_violation=sla_violation,
                starvation=starvation,
                previous_allocation=previous_allocation,
                slice_index=slice_index,
            )
            for slice_index in range(3)
        ],
        axis=0,
    ).astype(np.float32)


class PredictivePenaltyMLP(nn.Module):
    """Small MLP used by DAAC-lite to predict future delayed penalty."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Predict one future penalty scalar per input row."""

        return self.network(features).squeeze(-1)


class PredictivePenaltyModel:
    """DAAC-lite future penalty predictor.

    This module is intentionally small and self-contained:
    - input: per-slice step features
    - target: delayed future complaint/alignment penalty
    - loss: mean squared error

    Later phases can train it on rollout traces and use its predictions for
    reward correction without changing the base environment reward itself.
    """

    def __init__(
        self,
        input_dim: int = 24,
        hidden_device: str | None = None,
    ) -> None:
        self.input_dim = input_dim
        self.device = torch.device(hidden_device or "cpu")
        self.model = PredictivePenaltyMLP(input_dim=input_dim).to(self.device)

    def fit(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        *,
        epochs: int = 50,
        learning_rate: float = 1e-3,
        batch_size: int = 32,
    ) -> PredictivePenaltyTrainingSummary:
        """Train the predictive model using MSE on future penalty targets."""

        features = np.asarray(features, dtype=np.float32)
        targets = np.asarray(targets, dtype=np.float32).reshape(-1)

        if features.ndim != 2:
            raise ValueError("features must have shape [num_samples, input_dim].")
        if features.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected feature width {self.input_dim}, got {features.shape[1]}."
            )
        if targets.shape[0] != features.shape[0]:
            raise ValueError("features and targets must have the same number of rows.")
        if features.shape[0] == 0:
            raise ValueError("Cannot train predictive penalty model on zero samples.")

        dataset = TensorDataset(
            torch.from_numpy(features),
            torch.from_numpy(targets),
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        loss_fn = nn.MSELoss()
        final_loss = 0.0

        self.model.train()
        for _ in range(epochs):
            batch_losses: list[float] = []
            for batch_features, batch_targets in loader:
                batch_features = batch_features.to(self.device)
                batch_targets = batch_targets.to(self.device)

                optimizer.zero_grad()
                predictions = self.model(batch_features)
                loss = loss_fn(predictions, batch_targets)
                loss.backward()
                optimizer.step()
                batch_losses.append(float(loss.detach().cpu().item()))

            final_loss = float(np.mean(batch_losses))

        return PredictivePenaltyTrainingSummary(
            num_samples=int(features.shape[0]),
            epochs=int(epochs),
            learning_rate=float(learning_rate),
            batch_size=int(batch_size),
            final_mse_loss=float(final_loss),
        )

    def predict_batch(self, features: np.ndarray) -> np.ndarray:
        """Predict future penalties for a batch of feature rows."""

        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2:
            raise ValueError("features must have shape [num_samples, input_dim].")
        if features.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected feature width {self.input_dim}, got {features.shape[1]}."
            )

        self.model.eval()
        with torch.no_grad():
            tensor_features = torch.from_numpy(features).to(self.device)
            predictions = self.model(tensor_features).detach().cpu().numpy()
        return predictions.astype(np.float32)

    def predict_step_penalty(self, step_features: np.ndarray) -> float:
        """Predict one aggregated future penalty for a full environment step.

        The model predicts one penalty per slice feature row. We then average
        across the three slices to obtain a single step-level correction term
        that can later feed DAAC reward shaping.
        """

        step_features = np.asarray(step_features, dtype=np.float32)
        if step_features.shape != (3, self.input_dim):
            raise ValueError(
                f"step_features must have shape (3, {self.input_dim}), "
                f"got {step_features.shape}."
            )

        per_slice_predictions = self.predict_batch(step_features)
        return float(np.mean(per_slice_predictions))

    def save(self, path: str) -> None:
        """Save model weights to disk."""

        torch.save(
            {
                "input_dim": self.input_dim,
                "state_dict": self.model.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str, hidden_device: str | None = None) -> "PredictivePenaltyModel":
        """Load a predictive penalty model from disk."""

        checkpoint = torch.load(path, map_location=hidden_device or "cpu")
        model = cls(
            input_dim=int(checkpoint["input_dim"]),
            hidden_device=hidden_device,
        )
        model.model.load_state_dict(checkpoint["state_dict"])
        model.model.eval()
        return model

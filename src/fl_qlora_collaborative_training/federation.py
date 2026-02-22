"""Federated learning framework for LoRA adapter aggregation.

Implements FedAvg and weighted FedAvg for merging LoRA adapter updates
from multiple organizations. Only adapter parameters (A, B matrices)
are communicated -- base model weights remain frozen and are never shared.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from fl_qlora_collaborative_training.qlora import QLoRAModel

logger = logging.getLogger(__name__)


class AggregationStrategy(Enum):
    """Supported federated aggregation strategies."""

    FEDAVG = "fedavg"
    WEIGHTED_FEDAVG = "weighted_fedavg"


@dataclass
class FederatedRoundResult:
    """Results from a single federated round."""

    round_number: int
    participating_orgs: list[str]
    adapter_state: list[dict[str, np.ndarray]]
    communication_bytes: int
    org_losses: dict[str, float]
    global_loss: float | None = None


@dataclass
class Organization:
    """A simulated participant organization in the federation.

    Each organization holds private training data (never shared) and
    a local copy of the QLoRA model. During federated rounds, only
    the LoRA adapter parameters are communicated to the server.
    """

    name: str
    model: QLoRAModel
    train_x: np.ndarray
    train_y: np.ndarray
    val_x: np.ndarray | None = None
    val_y: np.ndarray | None = None
    local_epochs: int = 3
    learning_rate: float = 1e-3
    _rng: np.random.Generator = field(
        default_factory=lambda: np.random.default_rng(), init=False, repr=False
    )

    def local_train(self) -> float:
        """Run local training epochs on private data.

        Uses a simplified layer-wise training approach: for each layer,
        compute the forward activations, then apply gradient updates
        using the loss gradient with respect to that layer's output.

        Returns the final training loss after all local epochs.
        """
        losses: list[float] = []
        batch_size = min(32, self.train_x.shape[0])

        for _epoch in range(self.local_epochs):
            indices = self._rng.permutation(self.train_x.shape[0])
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, len(indices), batch_size):
                batch_idx = indices[start : start + batch_size]
                x_batch = self.train_x[batch_idx]
                y_batch = self.train_y[batch_idx]

                # Forward pass: collect activations at each layer
                activations: list[np.ndarray] = [x_batch]
                h = x_batch
                for i, layer in enumerate(self.model.layers):
                    h = layer.forward(h)
                    if i < len(self.model.layers) - 1:
                        h = np.maximum(h, 0)  # ReLU
                    activations.append(h)

                logits = activations[-1]

                # MSE loss
                loss = float(np.mean((logits - y_batch) ** 2))
                epoch_loss += loss
                n_batches += 1

                # Backward pass through layers in reverse
                grad = 2.0 * (logits - y_batch) / y_batch.shape[0]
                for i in reversed(range(len(self.model.layers))):
                    layer = self.model.layers[i]
                    layer_input = activations[i]

                    # Update this layer's adapter using the correct input
                    layer.train_step(layer_input, grad, lr=self.learning_rate)

                    if i > 0:
                        # Propagate gradient to previous layer
                        grad = grad @ layer.effective_weight
                        # ReLU gradient: zero out where activation was <= 0
                        relu_mask = (activations[i] > 0).astype(np.float32)
                        grad = grad * relu_mask

            avg_loss = epoch_loss / max(n_batches, 1)
            losses.append(avg_loss)

        final_loss = losses[-1] if losses else 0.0
        logger.debug("Org %s: local training loss = %.6f", self.name, final_loss)
        return final_loss

    def evaluate(self, x: np.ndarray | None = None, y: np.ndarray | None = None) -> float:
        """Evaluate model on given data or validation set. Returns MSE loss."""
        if x is None:
            x = self.val_x if self.val_x is not None else self.train_x
        if y is None:
            y = self.val_y if self.val_y is not None else self.train_y
        logits = self.model.forward(x)
        return float(np.mean((logits - y) ** 2))

    @property
    def data_size(self) -> int:
        """Number of training samples held by this organization."""
        return self.train_x.shape[0]


@dataclass
class FederatedServer:
    """Central federated learning server.

    Coordinates training rounds by distributing the global adapter state,
    collecting local updates, and aggregating them. The server never
    sees any organization's raw training data.
    """

    global_model: QLoRAModel
    organizations: list[Organization]
    strategy: AggregationStrategy = AggregationStrategy.FEDAVG
    history: list[FederatedRoundResult] = field(default_factory=list)

    def aggregate_adapters(
        self,
        org_states: list[tuple[str, list[dict[str, np.ndarray]], int]],
    ) -> list[dict[str, np.ndarray]]:
        """Aggregate adapter states from participating organizations.

        Args:
            org_states: List of (org_name, adapter_state, data_size) tuples.

        Returns:
            Aggregated adapter state.
        """
        if not org_states:
            return self.global_model.get_adapter_state()

        n_layers = len(org_states[0][1])

        if self.strategy == AggregationStrategy.WEIGHTED_FEDAVG:
            total_data = sum(ds for _, _, ds in org_states)
            weights = [ds / total_data for _, _, ds in org_states]
        else:
            weights = [1.0 / len(org_states)] * len(org_states)

        aggregated: list[dict[str, np.ndarray]] = []
        for layer_idx in range(n_layers):
            avg_A = np.zeros_like(org_states[0][1][layer_idx]["A"])
            avg_B = np.zeros_like(org_states[0][1][layer_idx]["B"])

            for (_, state, _), w in zip(org_states, weights):
                avg_A += w * state[layer_idx]["A"]
                avg_B += w * state[layer_idx]["B"]

            aggregated.append({"A": avg_A, "B": avg_B})

        return aggregated

    def run_round(
        self,
        round_number: int,
        participation_fraction: float = 1.0,
    ) -> FederatedRoundResult:
        """Execute a single federated training round.

        1. Distribute global adapter state to participants.
        2. Each participant trains locally on private data.
        3. Collect adapter updates and aggregate.
        4. Update global model.
        """
        rng = np.random.default_rng(round_number)

        # Select participating organizations
        n_participants = max(
            1, int(len(self.organizations) * participation_fraction)
        )
        selected_indices = rng.choice(
            len(self.organizations), size=n_participants, replace=False
        )
        participants = [self.organizations[i] for i in selected_indices]

        # Distribute global state
        global_state = self.global_model.get_adapter_state()
        for org in participants:
            org.model.load_adapter_state(global_state)

        # Local training
        org_losses: dict[str, float] = {}
        org_updates: list[tuple[str, list[dict[str, np.ndarray]], int]] = []
        for org in participants:
            loss = org.local_train()
            org_losses[org.name] = loss
            org_updates.append((org.name, org.model.get_adapter_state(), org.data_size))

        # Aggregation
        aggregated = self.aggregate_adapters(org_updates)
        self.global_model.load_adapter_state(aggregated)

        # Communication cost (upload only -- each org sends adapter state)
        comm_bytes = n_participants * self.global_model.adapter_bytes()

        result = FederatedRoundResult(
            round_number=round_number,
            participating_orgs=[org.name for org in participants],
            adapter_state=aggregated,
            communication_bytes=comm_bytes,
            org_losses=org_losses,
        )
        self.history.append(result)

        logger.info(
            "Round %d: %d orgs, avg loss %.6f, comm %.1f KB",
            round_number,
            n_participants,
            np.mean(list(org_losses.values())),
            comm_bytes / 1024,
        )

        return result

    def run_training(
        self,
        n_rounds: int,
        participation_fraction: float = 1.0,
    ) -> list[FederatedRoundResult]:
        """Run multiple federated training rounds."""
        results: list[FederatedRoundResult] = []
        for r in range(n_rounds):
            result = self.run_round(r, participation_fraction)
            results.append(result)
        return results

    def evaluate_global(
        self, test_x: np.ndarray, test_y: np.ndarray
    ) -> float:
        """Evaluate the global model on a held-out test set."""
        logits = self.global_model.forward(test_x)
        return float(np.mean((logits - test_y) ** 2))


def create_federation(
    orgs_data: list[dict[str, Any]],
    layer_dims: list[tuple[int, int]],
    rank: int = 8,
    alpha: float = 16.0,
    strategy: AggregationStrategy = AggregationStrategy.FEDAVG,
    local_epochs: int = 3,
    learning_rate: float = 1e-3,
) -> FederatedServer:
    """Factory function to create a fully configured federation.

    Args:
        orgs_data: List of dicts with keys 'name', 'train_x', 'train_y',
                   and optionally 'val_x', 'val_y'.
        layer_dims: Layer dimensions for the QLoRA model.
        rank: LoRA rank.
        alpha: LoRA alpha scaling.
        strategy: Aggregation strategy.
        local_epochs: Number of local training epochs per round.
        learning_rate: Local SGD learning rate.

    Returns:
        A configured FederatedServer ready for training.
    """
    global_model = QLoRAModel(layer_dims=layer_dims, rank=rank, alpha=alpha)

    organizations: list[Organization] = []
    for org_data in orgs_data:
        org_model = QLoRAModel(layer_dims=layer_dims, rank=rank, alpha=alpha)
        org_model.load_adapter_state(global_model.get_adapter_state())
        org = Organization(
            name=org_data["name"],
            model=org_model,
            train_x=org_data["train_x"],
            train_y=org_data["train_y"],
            val_x=org_data.get("val_x"),
            val_y=org_data.get("val_y"),
            local_epochs=local_epochs,
            learning_rate=learning_rate,
        )
        organizations.append(org)

    return FederatedServer(
        global_model=global_model,
        organizations=organizations,
        strategy=strategy,
    )

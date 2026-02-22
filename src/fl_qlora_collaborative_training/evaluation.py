"""Evaluation module for comparing training strategies.

Implements three training baselines for comparison:
1. Local-only: Each organization trains independently.
2. Centralized: All data pooled (privacy upper bound on accuracy).
3. Federated QLoRA: Collaborative training via adapter aggregation.

Reports task accuracy, communication cost, and privacy budget metrics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fl_qlora_collaborative_training.data import (
    SecurityDomain,
    generate_multi_org_data,
)
from fl_qlora_collaborative_training.federation import (
    AggregationStrategy,
    Organization,
    create_federation,
)
from fl_qlora_collaborative_training.privacy import DPConfig, PrivacyAccountant
from fl_qlora_collaborative_training.qlora import QLoRAModel

logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    """Results from a single training strategy evaluation."""

    strategy: str
    final_loss: float
    accuracy: float
    communication_bytes: int
    privacy_epsilon: float | None
    convergence_history: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentConfig:
    """Configuration for a full comparison experiment."""

    n_orgs: int = 5
    n_rounds: int = 20
    local_epochs: int = 3
    learning_rate: float = 1e-3
    rank: int = 8
    alpha: float = 16.0
    layer_dims: list[tuple[int, int]] = field(
        default_factory=lambda: [(128, 64), (64, 32), (32, 5)]
    )
    dp_epsilon: float | None = None
    dp_delta: float = 1e-5
    participation_fraction: float = 1.0
    seed: int = 42


def _compute_accuracy(model: QLoRAModel, x: np.ndarray, y: np.ndarray) -> float:
    """Compute classification accuracy (argmax match)."""
    logits = model.forward(x)
    pred = np.argmax(logits, axis=1)
    true = np.argmax(y, axis=1)
    return float(np.mean(pred == true))


def train_local_only(
    orgs_data: list[dict[str, Any]],
    test_x: np.ndarray,
    test_y: np.ndarray,
    config: ExperimentConfig,
) -> TrainingResult:
    """Train each organization independently and report average performance.

    This is the privacy-preserving lower bound -- no data is shared,
    but each org only learns from its own (potentially limited) data.
    """
    org_accuracies: list[float] = []
    convergence: list[float] = []

    for od in orgs_data:
        model = QLoRAModel(
            layer_dims=config.layer_dims, rank=config.rank, alpha=config.alpha
        )
        org = Organization(
            name=od["name"],
            model=model,
            train_x=od["train_x"],
            train_y=od["train_y"],
            local_epochs=config.local_epochs,
            learning_rate=config.learning_rate,
        )

        round_losses: list[float] = []
        for _ in range(config.n_rounds):
            loss = org.local_train()
            round_losses.append(loss)

        acc = _compute_accuracy(model, test_x, test_y)
        org_accuracies.append(acc)
        convergence.append(round_losses[-1] if round_losses else 0.0)

    avg_accuracy = float(np.mean(org_accuracies))
    avg_loss = float(np.mean(convergence))

    return TrainingResult(
        strategy="local_only",
        final_loss=avg_loss,
        accuracy=avg_accuracy,
        communication_bytes=0,
        privacy_epsilon=0.0,  # Perfect privacy -- no sharing
        convergence_history=convergence,
        metadata={"per_org_accuracy": org_accuracies},
    )


def train_centralized(
    orgs_data: list[dict[str, Any]],
    test_x: np.ndarray,
    test_y: np.ndarray,
    config: ExperimentConfig,
) -> TrainingResult:
    """Train on pooled data from all organizations (upper bound).

    This requires sharing all raw data -- maximum accuracy but zero
    privacy. Serves as the ceiling for federated approaches.
    """
    # Pool all training data
    all_x = np.concatenate([od["train_x"] for od in orgs_data], axis=0)
    all_y = np.concatenate([od["train_y"] for od in orgs_data], axis=0)

    model = QLoRAModel(
        layer_dims=config.layer_dims, rank=config.rank, alpha=config.alpha
    )
    org = Organization(
        name="centralized",
        model=model,
        train_x=all_x,
        train_y=all_y,
        local_epochs=config.local_epochs,
        learning_rate=config.learning_rate,
    )

    convergence: list[float] = []
    for _ in range(config.n_rounds):
        loss = org.local_train()
        convergence.append(loss)

    accuracy = _compute_accuracy(model, test_x, test_y)

    return TrainingResult(
        strategy="centralized",
        final_loss=convergence[-1] if convergence else 0.0,
        accuracy=accuracy,
        communication_bytes=0,  # Not applicable
        privacy_epsilon=None,  # No privacy
        convergence_history=convergence,
    )


def train_federated(
    orgs_data: list[dict[str, Any]],
    test_x: np.ndarray,
    test_y: np.ndarray,
    config: ExperimentConfig,
    strategy: AggregationStrategy = AggregationStrategy.FEDAVG,
) -> TrainingResult:
    """Train using federated QLoRA with optional differential privacy."""
    server = create_federation(
        orgs_data=orgs_data,
        layer_dims=config.layer_dims,
        rank=config.rank,
        alpha=config.alpha,
        strategy=strategy,
        local_epochs=config.local_epochs,
        learning_rate=config.learning_rate,
    )

    # Optional DP setup
    accountant: PrivacyAccountant | None = None
    if config.dp_epsilon is not None:
        dp_config = DPConfig(
            epsilon=config.dp_epsilon,
            delta=config.dp_delta,
        )
        accountant = PrivacyAccountant(dp_config)

    convergence: list[float] = []
    total_comm = 0

    for r in range(config.n_rounds):
        result = server.run_round(r, config.participation_fraction)
        avg_loss = float(np.mean(list(result.org_losses.values())))
        convergence.append(avg_loss)
        total_comm += result.communication_bytes

        if accountant is not None:
            accountant.step(sampling_rate=config.participation_fraction)

    accuracy = _compute_accuracy(server.global_model, test_x, test_y)
    eps = accountant.get_epsilon() if accountant else None

    return TrainingResult(
        strategy=f"federated_{strategy.value}",
        final_loss=convergence[-1] if convergence else 0.0,
        accuracy=accuracy,
        communication_bytes=total_comm,
        privacy_epsilon=eps,
        convergence_history=convergence,
        metadata={
            "n_rounds": config.n_rounds,
            "n_orgs": len(orgs_data),
            "participation_fraction": config.participation_fraction,
        },
    )


def run_full_comparison(
    config: ExperimentConfig | None = None,
) -> dict[str, TrainingResult]:
    """Run the full three-way comparison experiment.

    Returns a dictionary mapping strategy names to their results.
    """
    if config is None:
        config = ExperimentConfig()

    # Define organizations
    domains = [
        SecurityDomain.SOC_LOGS,
        SecurityDomain.THREAT_REPORTS,
        SecurityDomain.VULN_SCANS,
        SecurityDomain.INCIDENT_RESPONSE,
        SecurityDomain.NETWORK_TELEMETRY,
    ]
    org_configs = [
        {
            "name": f"org_{i}",
            "domain": domains[i % len(domains)],
            "n_samples": 400 + i * 50,
        }
        for i in range(config.n_orgs)
    ]

    orgs_data, test_data = generate_multi_org_data(
        org_configs=org_configs, global_seed=config.seed
    )
    test_x = test_data["test_x"]
    test_y = test_data["test_y"]

    results: dict[str, TrainingResult] = {}

    logger.info("Running local-only training...")
    results["local_only"] = train_local_only(orgs_data, test_x, test_y, config)

    logger.info("Running centralized training...")
    results["centralized"] = train_centralized(orgs_data, test_x, test_y, config)

    logger.info("Running federated QLoRA (FedAvg)...")
    results["federated_fedavg"] = train_federated(
        orgs_data, test_x, test_y, config, AggregationStrategy.FEDAVG
    )

    logger.info("Running federated QLoRA (Weighted FedAvg)...")
    results["federated_weighted"] = train_federated(
        orgs_data, test_x, test_y, config, AggregationStrategy.WEIGHTED_FEDAVG
    )

    return results


def analyze_convergence(results: dict[str, TrainingResult]) -> dict[str, Any]:
    """Analyze convergence behavior across training strategies.

    Returns metrics on convergence speed, stability, and final performance.
    """
    analysis: dict[str, Any] = {}

    for name, result in results.items():
        history = result.convergence_history
        if not history:
            continue

        # Convergence speed: rounds to reach 90% of final improvement
        initial = history[0]
        final = history[-1]
        improvement = initial - final
        target = initial - 0.9 * improvement if improvement > 0 else initial

        rounds_to_90 = len(history)
        for i, loss in enumerate(history):
            if loss <= target:
                rounds_to_90 = i + 1
                break

        # Stability: std of last 25% of losses
        tail = history[max(1, len(history) * 3 // 4) :]
        stability = float(np.std(tail)) if len(tail) > 1 else 0.0

        analysis[name] = {
            "final_loss": result.final_loss,
            "accuracy": result.accuracy,
            "rounds_to_90pct": rounds_to_90,
            "stability": stability,
            "total_improvement": float(improvement),
            "communication_kb": result.communication_bytes / 1024,
            "privacy_epsilon": result.privacy_epsilon,
        }

    return analysis


def analyze_participant_impact(
    base_config: ExperimentConfig | None = None,
    org_counts: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Analyze how the number of participants affects federated training.

    Runs the federated experiment with varying numbers of organizations
    and reports accuracy, communication cost, and convergence metrics.
    """
    if base_config is None:
        base_config = ExperimentConfig(n_rounds=10)
    if org_counts is None:
        org_counts = [2, 3, 5]

    results: list[dict[str, Any]] = []
    domains = list(SecurityDomain)

    for n_orgs in org_counts:
        config = ExperimentConfig(
            n_orgs=n_orgs,
            n_rounds=base_config.n_rounds,
            local_epochs=base_config.local_epochs,
            learning_rate=base_config.learning_rate,
            rank=base_config.rank,
            alpha=base_config.alpha,
            layer_dims=base_config.layer_dims,
            seed=base_config.seed,
        )

        org_configs = [
            {
                "name": f"org_{i}",
                "domain": domains[i % len(domains)],
                "n_samples": 400,
            }
            for i in range(n_orgs)
        ]

        orgs_data, test_data = generate_multi_org_data(
            org_configs=org_configs, global_seed=config.seed
        )

        fed_result = train_federated(
            orgs_data, test_data["test_x"], test_data["test_y"], config
        )

        results.append({
            "n_orgs": n_orgs,
            "accuracy": fed_result.accuracy,
            "final_loss": fed_result.final_loss,
            "communication_bytes": fed_result.communication_bytes,
            "convergence_history": fed_result.convergence_history,
        })

    return results

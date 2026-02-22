"""Analysis module for convergence, heterogeneity, and scaling experiments.

Provides functions to study:
- Convergence behavior under different federation sizes and configs.
- Impact of data heterogeneity on federated training quality.
- Communication-accuracy tradeoffs.
- Privacy-utility tradeoffs under differential privacy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from fl_qlora_collaborative_training.data import (
    SecurityDomain,
    compute_data_heterogeneity,
    generate_multi_org_data,
)
from fl_qlora_collaborative_training.evaluation import (
    ExperimentConfig,
    train_federated,
)

logger = logging.getLogger(__name__)


@dataclass
class AnalysisResult:
    """Container for analysis experiment results."""

    experiment: str
    varied_parameter: str
    parameter_values: list[float]
    accuracies: list[float]
    losses: list[float]
    communication_costs: list[int]
    metadata: dict[str, Any] = field(default_factory=dict)


def convergence_analysis(
    n_rounds_list: list[int] | None = None,
    config: ExperimentConfig | None = None,
) -> AnalysisResult:
    """Analyze convergence behavior with varying training duration.

    Shows how accuracy and loss evolve as more federated rounds
    are executed, revealing convergence speed and plateau behavior.
    """
    if n_rounds_list is None:
        n_rounds_list = [5, 10, 15, 20, 30]
    if config is None:
        config = ExperimentConfig()

    domains = list(SecurityDomain)
    org_configs = [
        {
            "name": f"org_{i}",
            "domain": domains[i % len(domains)],
            "n_samples": 400,
        }
        for i in range(config.n_orgs)
    ]

    orgs_data, test_data = generate_multi_org_data(
        org_configs=org_configs, global_seed=config.seed
    )
    test_x, test_y = test_data["test_x"], test_data["test_y"]

    accuracies: list[float] = []
    losses: list[float] = []
    comm_costs: list[int] = []

    for n_rounds in n_rounds_list:
        exp_config = ExperimentConfig(
            n_orgs=config.n_orgs,
            n_rounds=n_rounds,
            local_epochs=config.local_epochs,
            learning_rate=config.learning_rate,
            rank=config.rank,
            alpha=config.alpha,
            layer_dims=config.layer_dims,
            seed=config.seed,
        )
        result = train_federated(orgs_data, test_x, test_y, exp_config)
        accuracies.append(result.accuracy)
        losses.append(result.final_loss)
        comm_costs.append(result.communication_bytes)

    return AnalysisResult(
        experiment="convergence",
        varied_parameter="n_rounds",
        parameter_values=[float(n) for n in n_rounds_list],
        accuracies=accuracies,
        losses=losses,
        communication_costs=comm_costs,
    )


def heterogeneity_analysis(
    noise_levels: list[float] | None = None,
    config: ExperimentConfig | None = None,
) -> AnalysisResult:
    """Analyze impact of data heterogeneity on federated training.

    Varies the noise scale across organizations to control how
    different each org's data distribution is, then measures
    the effect on federated model accuracy.
    """
    if noise_levels is None:
        noise_levels = [0.1, 0.3, 0.5, 1.0, 2.0]
    if config is None:
        config = ExperimentConfig(n_rounds=15)

    domains = list(SecurityDomain)
    accuracies: list[float] = []
    losses: list[float] = []
    comm_costs: list[int] = []
    heterogeneity_scores: list[float] = []

    for noise in noise_levels:
        org_configs = [
            {
                "name": f"org_{i}",
                "domain": domains[i % len(domains)],
                "n_samples": 400,
                "noise_scale": noise,
            }
            for i in range(config.n_orgs)
        ]

        orgs_data, test_data = generate_multi_org_data(
            org_configs=org_configs, global_seed=config.seed
        )

        het = compute_data_heterogeneity(orgs_data)
        heterogeneity_scores.append(het["feature_divergence"])

        result = train_federated(
            orgs_data,
            test_data["test_x"],
            test_data["test_y"],
            ExperimentConfig(
                n_orgs=config.n_orgs,
                n_rounds=config.n_rounds,
                local_epochs=config.local_epochs,
                learning_rate=config.learning_rate,
                rank=config.rank,
                alpha=config.alpha,
                layer_dims=config.layer_dims,
                seed=config.seed,
            ),
        )
        accuracies.append(result.accuracy)
        losses.append(result.final_loss)
        comm_costs.append(result.communication_bytes)

    return AnalysisResult(
        experiment="heterogeneity",
        varied_parameter="noise_scale",
        parameter_values=noise_levels,
        accuracies=accuracies,
        losses=losses,
        communication_costs=comm_costs,
        metadata={"heterogeneity_scores": heterogeneity_scores},
    )


def participant_scaling_analysis(
    org_counts: list[int] | None = None,
    config: ExperimentConfig | None = None,
) -> AnalysisResult:
    """Analyze how accuracy and cost scale with number of participants.

    More participants bring more data diversity but also increase
    communication overhead and potential for non-IID degradation.
    """
    if org_counts is None:
        org_counts = [2, 3, 5, 7, 10]
    if config is None:
        config = ExperimentConfig(n_rounds=15)

    domains = list(SecurityDomain)
    accuracies: list[float] = []
    losses: list[float] = []
    comm_costs: list[int] = []

    for n_orgs in org_counts:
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

        result = train_federated(
            orgs_data,
            test_data["test_x"],
            test_data["test_y"],
            ExperimentConfig(
                n_orgs=n_orgs,
                n_rounds=config.n_rounds,
                local_epochs=config.local_epochs,
                learning_rate=config.learning_rate,
                rank=config.rank,
                alpha=config.alpha,
                layer_dims=config.layer_dims,
                seed=config.seed,
            ),
        )
        accuracies.append(result.accuracy)
        losses.append(result.final_loss)
        comm_costs.append(result.communication_bytes)

    return AnalysisResult(
        experiment="participant_scaling",
        varied_parameter="n_orgs",
        parameter_values=[float(n) for n in org_counts],
        accuracies=accuracies,
        losses=losses,
        communication_costs=comm_costs,
    )


def privacy_utility_analysis(
    epsilon_values: list[float] | None = None,
    config: ExperimentConfig | None = None,
) -> AnalysisResult:
    """Analyze the privacy-utility tradeoff under differential privacy.

    Varies the DP epsilon budget and measures resulting accuracy,
    showing how much utility is sacrificed for stronger privacy.
    """
    if epsilon_values is None:
        epsilon_values = [0.5, 1.0, 2.0, 5.0, 10.0]
    if config is None:
        config = ExperimentConfig(n_rounds=15)

    domains = list(SecurityDomain)
    org_configs = [
        {
            "name": f"org_{i}",
            "domain": domains[i % len(domains)],
            "n_samples": 400,
        }
        for i in range(config.n_orgs)
    ]
    orgs_data, test_data = generate_multi_org_data(
        org_configs=org_configs, global_seed=config.seed
    )

    accuracies: list[float] = []
    losses: list[float] = []
    comm_costs: list[int] = []

    for eps in epsilon_values:
        exp_config = ExperimentConfig(
            n_orgs=config.n_orgs,
            n_rounds=config.n_rounds,
            local_epochs=config.local_epochs,
            learning_rate=config.learning_rate,
            rank=config.rank,
            alpha=config.alpha,
            layer_dims=config.layer_dims,
            dp_epsilon=eps,
            dp_delta=config.dp_delta,
            seed=config.seed,
        )
        result = train_federated(
            orgs_data, test_data["test_x"], test_data["test_y"], exp_config
        )
        accuracies.append(result.accuracy)
        losses.append(result.final_loss)
        comm_costs.append(result.communication_bytes)

    return AnalysisResult(
        experiment="privacy_utility",
        varied_parameter="dp_epsilon",
        parameter_values=epsilon_values,
        accuracies=accuracies,
        losses=losses,
        communication_costs=comm_costs,
    )


def format_analysis_report(results: list[AnalysisResult]) -> str:
    """Format analysis results as a plain-text report."""
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("Federated QLoRA Analysis Report")
    lines.append("=" * 72)

    for result in results:
        lines.append("")
        lines.append(f"Experiment: {result.experiment}")
        lines.append(f"Varied: {result.varied_parameter}")
        lines.append("-" * 50)
        lines.append(
            f"{'Value':>10} | {'Accuracy':>10} | {'Loss':>12} | {'Comm (KB)':>10}"
        )
        lines.append("-" * 50)

        for val, acc, loss, comm in zip(
            result.parameter_values,
            result.accuracies,
            result.losses,
            result.communication_costs,
        ):
            lines.append(
                f"{val:>10.2f} | {acc:>10.4f} | {loss:>12.6f} | {comm / 1024:>10.1f}"
            )

        lines.append("")

    lines.append("=" * 72)
    return "\n".join(lines)

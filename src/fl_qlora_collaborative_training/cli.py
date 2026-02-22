"""Command-line interface for federated QLoRA experiments.

Provides three main commands:
- run:     Execute the full three-way comparison experiment.
- analyze: Run detailed analysis experiments (convergence, heterogeneity, scaling, privacy).
- report:  Generate a formatted summary report of experiment results.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

import click

from fl_qlora_collaborative_training.analysis import (
    AnalysisResult,
    convergence_analysis,
    format_analysis_report,
    heterogeneity_analysis,
    participant_scaling_analysis,
    privacy_utility_analysis,
)
from fl_qlora_collaborative_training.evaluation import (
    ExperimentConfig,
    analyze_convergence,
    run_full_comparison,
)


def _setup_logging(verbose: bool) -> None:
    """Configure logging based on verbosity."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )


def _result_to_dict(result: Any) -> dict[str, Any]:
    """Convert a TrainingResult or AnalysisResult to a serializable dict."""
    if hasattr(result, "convergence_history"):
        return {
            "strategy": getattr(result, "strategy", ""),
            "final_loss": result.final_loss,
            "accuracy": result.accuracy,
            "communication_bytes": getattr(result, "communication_bytes", 0),
            "privacy_epsilon": getattr(result, "privacy_epsilon", None),
            "convergence_steps": len(result.convergence_history),
        }
    return {}


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging.")
def main(verbose: bool) -> None:
    """Federated QLoRA: collaborative LLM fine-tuning experiments."""
    _setup_logging(verbose)


@main.command()
@click.option("--n-orgs", default=5, help="Number of simulated organizations.")
@click.option("--n-rounds", default=20, help="Number of federated rounds.")
@click.option("--rank", default=8, help="LoRA rank.")
@click.option("--learning-rate", default=1e-3, type=float, help="Local learning rate.")
@click.option("--dp-epsilon", default=None, type=float, help="DP epsilon (None = no DP).")
@click.option("--seed", default=42, type=int, help="Random seed.")
@click.option("--output", "-o", default=None, help="Output JSON file path.")
def run(
    n_orgs: int,
    n_rounds: int,
    rank: int,
    learning_rate: float,
    dp_epsilon: float | None,
    seed: int,
    output: str | None,
) -> None:
    """Run the full three-way comparison experiment."""
    config = ExperimentConfig(
        n_orgs=n_orgs,
        n_rounds=n_rounds,
        rank=rank,
        learning_rate=learning_rate,
        dp_epsilon=dp_epsilon,
        seed=seed,
    )

    logger = logging.getLogger(__name__)
    logger.info("Starting experiment: %d orgs, %d rounds, rank=%d", n_orgs, n_rounds, rank)

    results = run_full_comparison(config)
    convergence = analyze_convergence(results)

    # Format output
    output_data: dict[str, Any] = {
        "config": {
            "n_orgs": n_orgs,
            "n_rounds": n_rounds,
            "rank": rank,
            "learning_rate": learning_rate,
            "dp_epsilon": dp_epsilon,
            "seed": seed,
        },
        "results": {name: _result_to_dict(r) for name, r in results.items()},
        "convergence_analysis": convergence,
    }

    json_str = json.dumps(output_data, indent=2, default=str)

    if output:
        with open(output, "w") as f:
            f.write(json_str)
        logger.info("Results written to %s", output)
    else:
        click.echo(json_str)


@main.command()
@click.option(
    "--experiment",
    "-e",
    multiple=True,
    type=click.Choice(["convergence", "heterogeneity", "scaling", "privacy", "all"]),
    default=["all"],
    help="Which analysis experiments to run.",
)
@click.option("--n-rounds", default=10, help="Rounds per experiment.")
@click.option("--seed", default=42, type=int, help="Random seed.")
@click.option("--output", "-o", default=None, help="Output JSON file path.")
def analyze(
    experiment: tuple[str, ...],
    n_rounds: int,
    seed: int,
    output: str | None,
) -> None:
    """Run detailed analysis experiments."""
    logger = logging.getLogger(__name__)
    config = ExperimentConfig(n_rounds=n_rounds, seed=seed)
    experiments = set(experiment)
    run_all = "all" in experiments

    analysis_results: list[AnalysisResult] = []

    if run_all or "convergence" in experiments:
        logger.info("Running convergence analysis...")
        analysis_results.append(convergence_analysis(config=config))

    if run_all or "heterogeneity" in experiments:
        logger.info("Running heterogeneity analysis...")
        analysis_results.append(heterogeneity_analysis(config=config))

    if run_all or "scaling" in experiments:
        logger.info("Running participant scaling analysis...")
        analysis_results.append(
            participant_scaling_analysis(org_counts=[2, 3, 5], config=config)
        )

    if run_all or "privacy" in experiments:
        logger.info("Running privacy-utility analysis...")
        analysis_results.append(
            privacy_utility_analysis(epsilon_values=[1.0, 2.0, 5.0], config=config)
        )

    # Serialize
    output_data = []
    for ar in analysis_results:
        output_data.append({
            "experiment": ar.experiment,
            "varied_parameter": ar.varied_parameter,
            "parameter_values": ar.parameter_values,
            "accuracies": ar.accuracies,
            "losses": ar.losses,
            "communication_kb": [c / 1024 for c in ar.communication_costs],
        })

    json_str = json.dumps(output_data, indent=2, default=str)

    if output:
        with open(output, "w") as f:
            f.write(json_str)
        logger.info("Analysis written to %s", output)
    else:
        click.echo(json_str)


@main.command()
@click.option("--n-rounds", default=10, help="Rounds for experiments.")
@click.option("--seed", default=42, type=int, help="Random seed.")
def report(n_rounds: int, seed: int) -> None:
    """Generate a formatted summary report."""
    logger = logging.getLogger(__name__)
    config = ExperimentConfig(n_rounds=n_rounds, seed=seed)

    logger.info("Generating report...")

    # Run compact analysis suite
    analysis_results = [
        convergence_analysis(
            n_rounds_list=[5, 10, 15], config=config
        ),
        participant_scaling_analysis(
            org_counts=[2, 3, 5], config=config
        ),
        privacy_utility_analysis(
            epsilon_values=[1.0, 5.0, 10.0], config=config
        ),
    ]

    report_text = format_analysis_report(analysis_results)
    click.echo(report_text)


if __name__ == "__main__":
    main()

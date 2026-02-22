"""Tests for evaluation module."""

from __future__ import annotations

import pytest

from fl_qlora_collaborative_training.data import SecurityDomain, generate_multi_org_data
from fl_qlora_collaborative_training.evaluation import (
    ExperimentConfig,
    analyze_convergence,
    run_full_comparison,
    train_centralized,
    train_federated,
    train_local_only,
)


@pytest.fixture()
def small_experiment_data() -> tuple:
    """Generate a small dataset for fast testing."""
    org_configs = [
        {"name": "org_0", "domain": SecurityDomain.SOC_LOGS, "n_samples": 100},
        {"name": "org_1", "domain": SecurityDomain.THREAT_REPORTS, "n_samples": 100},
        {"name": "org_2", "domain": SecurityDomain.VULN_SCANS, "n_samples": 100},
    ]
    orgs_data, test_data = generate_multi_org_data(org_configs=org_configs, global_seed=42)
    return orgs_data, test_data["test_x"], test_data["test_y"]


@pytest.fixture()
def small_config() -> ExperimentConfig:
    """Small experiment config for fast tests."""
    return ExperimentConfig(
        n_orgs=3,
        n_rounds=3,
        local_epochs=1,
        rank=4,
        layer_dims=[(128, 32), (32, 5)],
        seed=42,
    )


class TestTrainLocalOnly:
    def test_returns_valid_result(
        self, small_experiment_data: tuple, small_config: ExperimentConfig
    ) -> None:
        orgs_data, test_x, test_y = small_experiment_data
        result = train_local_only(orgs_data, test_x, test_y, small_config)

        assert result.strategy == "local_only"
        assert 0.0 <= result.accuracy <= 1.0
        assert result.communication_bytes == 0
        assert result.privacy_epsilon == 0.0


class TestTrainCentralized:
    def test_returns_valid_result(
        self, small_experiment_data: tuple, small_config: ExperimentConfig
    ) -> None:
        orgs_data, test_x, test_y = small_experiment_data
        result = train_centralized(orgs_data, test_x, test_y, small_config)

        assert result.strategy == "centralized"
        assert 0.0 <= result.accuracy <= 1.0
        assert result.privacy_epsilon is None


class TestTrainFederated:
    def test_returns_valid_result(
        self, small_experiment_data: tuple, small_config: ExperimentConfig
    ) -> None:
        orgs_data, test_x, test_y = small_experiment_data
        result = train_federated(orgs_data, test_x, test_y, small_config)

        assert "federated" in result.strategy
        assert 0.0 <= result.accuracy <= 1.0
        assert result.communication_bytes > 0
        assert len(result.convergence_history) == small_config.n_rounds


class TestFullComparison:
    def test_returns_all_strategies(self) -> None:
        config = ExperimentConfig(
            n_orgs=2, n_rounds=2, local_epochs=1,
            rank=4, layer_dims=[(128, 32), (32, 5)], seed=42,
        )
        results = run_full_comparison(config)

        assert "local_only" in results
        assert "centralized" in results
        assert "federated_fedavg" in results
        assert "federated_weighted" in results


class TestAnalyzeConvergence:
    def test_convergence_metrics(self) -> None:
        config = ExperimentConfig(
            n_orgs=2, n_rounds=3, local_epochs=1,
            rank=4, layer_dims=[(128, 32), (32, 5)], seed=42,
        )
        results = run_full_comparison(config)
        analysis = analyze_convergence(results)

        for name in results:
            if results[name].convergence_history:
                assert name in analysis
                assert "rounds_to_90pct" in analysis[name]
                assert "stability" in analysis[name]

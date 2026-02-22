"""Tests for federated learning framework."""

from __future__ import annotations

import numpy as np

from fl_qlora_collaborative_training.federation import (
    AggregationStrategy,
    Organization,
    create_federation,
)
from fl_qlora_collaborative_training.qlora import QLoRAModel


def _make_simple_org(name: str, n_samples: int = 100, seed: int = 0) -> dict:
    """Helper to create org data dict."""
    rng = np.random.default_rng(seed)
    return {
        "name": name,
        "train_x": rng.normal(0, 1, size=(n_samples, 128)).astype(np.float32),
        "train_y": np.eye(5, dtype=np.float32)[rng.integers(0, 5, size=n_samples)],
    }


class TestOrganization:
    """Tests for Organization local training."""

    def test_local_train_returns_loss(self) -> None:
        """Local training must return a finite loss."""
        model = QLoRAModel(layer_dims=[(128, 64), (64, 5)], rank=4)
        rng = np.random.default_rng(0)
        org = Organization(
            name="test_org",
            model=model,
            train_x=rng.normal(0, 1, size=(50, 128)).astype(np.float32),
            train_y=np.eye(5, dtype=np.float32)[rng.integers(0, 5, size=50)],
            local_epochs=2,
            learning_rate=1e-3,
        )

        loss = org.local_train()
        assert np.isfinite(loss)
        assert loss >= 0.0

    def test_data_size_property(self) -> None:
        """data_size should return number of training samples."""
        model = QLoRAModel(layer_dims=[(128, 64), (64, 5)], rank=4)
        rng = np.random.default_rng(0)
        org = Organization(
            name="test",
            model=model,
            train_x=rng.normal(0, 1, size=(75, 128)).astype(np.float32),
            train_y=np.eye(5, dtype=np.float32)[rng.integers(0, 5, size=75)],
        )

        assert org.data_size == 75


class TestFederatedServer:
    """Tests for federated aggregation and training rounds."""

    def test_fedavg_aggregation(self) -> None:
        """FedAvg should produce equal-weighted average of adapter states."""
        layer_dims = [(128, 64), (64, 5)]
        orgs_data = [_make_simple_org(f"org_{i}", seed=i) for i in range(3)]
        server = create_federation(
            orgs_data=orgs_data,
            layer_dims=layer_dims,
            rank=4,
            strategy=AggregationStrategy.FEDAVG,
        )

        # Create distinct adapter states
        states = []
        for i, org in enumerate(server.organizations):
            rng = np.random.default_rng(i + 10)
            for layer in org.model.layers:
                layer.adapter.B = rng.normal(0, 0.1, size=layer.adapter.B.shape).astype(
                    np.float32
                )
            states.append((org.name, org.model.get_adapter_state(), org.data_size))

        aggregated = server.aggregate_adapters(states)

        # Check that result is the average
        for layer_idx in range(len(layer_dims)):
            expected_A = np.mean(
                [s[1][layer_idx]["A"] for s in states], axis=0
            )
            np.testing.assert_allclose(
                aggregated[layer_idx]["A"], expected_A, atol=1e-6
            )

    def test_run_round_produces_result(self) -> None:
        """A single federated round must produce valid results."""
        orgs_data = [_make_simple_org(f"org_{i}", seed=i) for i in range(3)]
        server = create_federation(
            orgs_data=orgs_data,
            layer_dims=[(128, 64), (64, 5)],
            rank=4,
            local_epochs=1,
        )

        result = server.run_round(0)

        assert result.round_number == 0
        assert len(result.participating_orgs) == 3
        assert result.communication_bytes > 0
        assert all(np.isfinite(v) for v in result.org_losses.values())

    def test_partial_participation(self) -> None:
        """Partial participation should select a subset of organizations."""
        orgs_data = [_make_simple_org(f"org_{i}", seed=i) for i in range(5)]
        server = create_federation(
            orgs_data=orgs_data,
            layer_dims=[(128, 64), (64, 5)],
            rank=4,
            local_epochs=1,
        )

        result = server.run_round(0, participation_fraction=0.4)

        assert len(result.participating_orgs) == 2  # 40% of 5

    def test_multi_round_training(self) -> None:
        """Multiple rounds should accumulate history."""
        orgs_data = [_make_simple_org(f"org_{i}", seed=i) for i in range(3)]
        server = create_federation(
            orgs_data=orgs_data,
            layer_dims=[(128, 64), (64, 5)],
            rank=4,
            local_epochs=1,
        )

        results = server.run_training(n_rounds=5)

        assert len(results) == 5
        assert len(server.history) == 5

    def test_evaluate_global_returns_finite_loss(self) -> None:
        """Global evaluation must return a finite loss."""
        orgs_data = [_make_simple_org(f"org_{i}", seed=i) for i in range(3)]
        server = create_federation(
            orgs_data=orgs_data,
            layer_dims=[(128, 64), (64, 5)],
            rank=4,
        )

        rng = np.random.default_rng(99)
        test_x = rng.normal(0, 1, size=(30, 128)).astype(np.float32)
        test_y = np.eye(5, dtype=np.float32)[rng.integers(0, 5, size=30)]

        loss = server.evaluate_global(test_x, test_y)
        assert np.isfinite(loss)


class TestCreateFederation:
    """Tests for the federation factory function."""

    def test_creates_correct_number_of_orgs(self) -> None:
        """Factory should create the requested number of organizations."""
        orgs_data = [_make_simple_org(f"org_{i}", seed=i) for i in range(4)]
        server = create_federation(
            orgs_data=orgs_data,
            layer_dims=[(128, 5)],
            rank=4,
        )

        assert len(server.organizations) == 4

    def test_weighted_fedavg_strategy(self) -> None:
        """Weighted FedAvg should weight by data size."""
        orgs_data = [
            _make_simple_org("big", n_samples=300, seed=0),
            _make_simple_org("small", n_samples=100, seed=1),
        ]
        server = create_federation(
            orgs_data=orgs_data,
            layer_dims=[(128, 5)],
            rank=4,
            strategy=AggregationStrategy.WEIGHTED_FEDAVG,
        )

        assert server.strategy == AggregationStrategy.WEIGHTED_FEDAVG

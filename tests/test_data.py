"""Tests for synthetic data generation."""

from __future__ import annotations

import numpy as np

from fl_qlora_collaborative_training.data import (
    FEATURE_DIM,
    NUM_CLASSES,
    SecurityDataConfig,
    SecurityDomain,
    compute_data_heterogeneity,
    generate_multi_org_data,
    generate_org_data,
)


class TestGenerateOrgData:
    """Tests for single-organization data generation."""

    def test_output_shapes(self) -> None:
        """Generated data should have correct shapes."""
        config = SecurityDataConfig(n_samples=100, seed=0)
        data = generate_org_data(SecurityDomain.SOC_LOGS, config)

        assert data["train_x"].shape == (80, FEATURE_DIM)
        assert data["train_y"].shape == (80, NUM_CLASSES)
        assert data["val_x"].shape == (20, FEATURE_DIM)
        assert data["val_y"].shape == (20, NUM_CLASSES)

    def test_labels_are_one_hot(self) -> None:
        """Labels should be valid one-hot vectors."""
        config = SecurityDataConfig(n_samples=50, seed=1)
        data = generate_org_data(SecurityDomain.THREAT_REPORTS, config)

        # Each row sums to 1 and has exactly one 1
        row_sums = data["train_y"].sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0)
        row_maxes = data["train_y"].max(axis=1)
        np.testing.assert_allclose(row_maxes, 1.0)

    def test_domain_feature_emphasis(self) -> None:
        """Different domains should emphasize different feature ranges."""
        config = SecurityDataConfig(n_samples=500, seed=2)
        soc = generate_org_data(SecurityDomain.SOC_LOGS, config)
        threat = generate_org_data(SecurityDomain.THREAT_REPORTS, config)

        # SOC should have higher variance in features 0-15
        soc_var_0_16 = np.var(soc["train_x"][:, :16])
        threat_var_0_16 = np.var(threat["train_x"][:, :16])
        assert soc_var_0_16 > threat_var_0_16

    def test_reproducibility(self) -> None:
        """Same seed should produce identical data."""
        config1 = SecurityDataConfig(n_samples=50, seed=42)
        config2 = SecurityDataConfig(n_samples=50, seed=42)
        data1 = generate_org_data(SecurityDomain.VULN_SCANS, config1)
        data2 = generate_org_data(SecurityDomain.VULN_SCANS, config2)

        np.testing.assert_array_equal(data1["train_x"], data2["train_x"])
        np.testing.assert_array_equal(data1["train_y"], data2["train_y"])


class TestMultiOrgData:
    """Tests for multi-organization data generation."""

    def test_default_generates_five_orgs(self) -> None:
        """Default config should produce 5 organizations."""
        orgs_data, test_data = generate_multi_org_data(global_seed=0)

        assert len(orgs_data) == 5
        assert "test_x" in test_data
        assert "test_y" in test_data

    def test_custom_org_configs(self) -> None:
        """Custom configs should be respected."""
        configs = [
            {"name": "A", "domain": SecurityDomain.SOC_LOGS, "n_samples": 200},
            {"name": "B", "domain": SecurityDomain.VULN_SCANS, "n_samples": 300},
        ]
        orgs_data, test_data = generate_multi_org_data(org_configs=configs, global_seed=0)

        assert len(orgs_data) == 2
        assert orgs_data[0]["name"] == "A"
        assert orgs_data[1]["name"] == "B"
        # 80% train, 20% val
        assert orgs_data[0]["train_x"].shape[0] == 160
        assert orgs_data[1]["train_x"].shape[0] == 240


class TestHeterogeneity:
    """Tests for heterogeneity metrics."""

    def test_single_org_returns_zero(self) -> None:
        """Single organization should have zero heterogeneity."""
        orgs_data = [
            {
                "train_x": np.random.default_rng(0).normal(0, 1, size=(50, 128)).astype(
                    np.float32
                ),
                "train_y": np.eye(5, dtype=np.float32)[:5].repeat(10, axis=0),
            }
        ]
        result = compute_data_heterogeneity(orgs_data)

        assert result["feature_divergence"] == 0.0
        assert result["n_orgs"] == 1

    def test_different_domains_have_positive_divergence(self) -> None:
        """Organizations with different domains should show positive divergence."""
        orgs_data, _ = generate_multi_org_data(global_seed=42)
        result = compute_data_heterogeneity(orgs_data)

        assert result["feature_divergence"] > 0.0
        assert result["n_orgs"] == 5

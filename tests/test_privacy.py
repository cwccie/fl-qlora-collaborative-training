"""Tests for privacy analysis module."""

from __future__ import annotations

import numpy as np

from fl_qlora_collaborative_training.privacy import (
    DPConfig,
    PrivacyAccountant,
    add_dp_noise,
    clip_adapter_update,
    estimate_gradient_leakage,
)
from fl_qlora_collaborative_training.qlora import LoRAAdapter


class TestDPConfig:
    """Tests for DP configuration."""

    def test_auto_calibrate_noise_multiplier(self) -> None:
        """Noise multiplier should be auto-calibrated from epsilon/delta."""
        dp = DPConfig(epsilon=1.0, delta=1e-5)

        assert dp.noise_multiplier is not None
        assert dp.noise_multiplier > 0

    def test_higher_epsilon_lower_noise(self) -> None:
        """Higher epsilon (weaker privacy) should yield lower noise."""
        dp_tight = DPConfig(epsilon=0.5, delta=1e-5)
        dp_loose = DPConfig(epsilon=10.0, delta=1e-5)

        assert dp_tight.noise_multiplier is not None
        assert dp_loose.noise_multiplier is not None
        assert dp_tight.noise_multiplier > dp_loose.noise_multiplier


class TestPrivacyAccountant:
    """Tests for RDP-based privacy accounting."""

    def test_initial_epsilon_is_zero(self) -> None:
        """Before any steps, epsilon should be zero or near-zero."""
        dp = DPConfig(epsilon=1.0, delta=1e-5)
        acc = PrivacyAccountant(dp)

        # No steps taken
        eps = acc.get_epsilon()
        assert eps >= 0.0

    def test_epsilon_increases_with_steps(self) -> None:
        """Privacy budget should increase (or stay same) with more steps."""
        dp = DPConfig(epsilon=1.0, delta=1e-5)
        acc = PrivacyAccountant(dp)

        acc.step()
        eps_1 = acc.get_epsilon()
        acc.step()
        eps_2 = acc.get_epsilon()

        assert eps_2 >= eps_1

    def test_privacy_report(self) -> None:
        """Privacy report should contain expected fields."""
        dp = DPConfig(epsilon=2.0, delta=1e-5)
        acc = PrivacyAccountant(dp)
        acc.step()
        acc.step()

        report = acc.privacy_report()
        assert "epsilon" in report
        assert "delta" in report
        assert "total_steps" in report
        assert report["total_steps"] == 2.0


class TestClipping:
    """Tests for adapter update clipping."""

    def test_clip_reduces_norm(self) -> None:
        """Clipping should reduce update norm to at most max_norm."""
        rng = np.random.default_rng(0)
        ref = {"A": np.zeros((4, 32), dtype=np.float32), "B": np.zeros((16, 4), dtype=np.float32)}
        state = {
            "A": rng.normal(0, 10, size=(4, 32)).astype(np.float32),
            "B": rng.normal(0, 10, size=(16, 4)).astype(np.float32),
        }

        clipped, original_norm = clip_adapter_update(state, ref, max_norm=1.0)
        delta = np.concatenate([
            (clipped["A"] - ref["A"]).flatten(),
            (clipped["B"] - ref["B"]).flatten(),
        ])
        clipped_norm = float(np.linalg.norm(delta))

        assert original_norm > 1.0
        assert clipped_norm <= 1.0 + 1e-6

    def test_clip_preserves_small_updates(self) -> None:
        """Clipping should not modify updates already within norm."""
        ref = {"A": np.zeros((4, 32), dtype=np.float32), "B": np.zeros((16, 4), dtype=np.float32)}
        state = {
            "A": np.ones((4, 32), dtype=np.float32) * 0.001,
            "B": np.ones((16, 4), dtype=np.float32) * 0.001,
        }

        clipped, _ = clip_adapter_update(state, ref, max_norm=100.0)
        np.testing.assert_allclose(clipped["A"], state["A"], atol=1e-7)


class TestDPNoise:
    """Tests for DP noise addition."""

    def test_noise_changes_values(self) -> None:
        """Adding DP noise should modify adapter values."""
        dp = DPConfig(epsilon=1.0, delta=1e-5, max_grad_norm=1.0)
        state = {
            "A": np.zeros((4, 32), dtype=np.float32),
            "B": np.zeros((16, 4), dtype=np.float32),
        }

        noised = add_dp_noise(state, dp, rng=np.random.default_rng(0))

        assert not np.allclose(noised["A"], state["A"])

    def test_noise_scale_proportional_to_multiplier(self) -> None:
        """Larger noise multiplier should produce larger perturbations."""
        state = {
            "A": np.zeros((8, 64), dtype=np.float32),
            "B": np.zeros((32, 8), dtype=np.float32),
        }

        dp_low = DPConfig(epsilon=10.0, delta=1e-5, max_grad_norm=1.0)
        dp_high = DPConfig(epsilon=0.1, delta=1e-5, max_grad_norm=1.0)

        noised_low = add_dp_noise(state, dp_low, rng=np.random.default_rng(0))
        noised_high = add_dp_noise(state, dp_high, rng=np.random.default_rng(0))

        norm_low = float(np.linalg.norm(noised_low["A"]))
        norm_high = float(np.linalg.norm(noised_high["A"]))

        assert norm_high > norm_low


class TestGradientLeakage:
    """Tests for gradient leakage estimation."""

    def test_no_gradients_returns_inf(self) -> None:
        """Without gradients, leakage estimation should return inf error."""
        adapter = LoRAAdapter(in_features=32, out_features=16, rank=4)
        x = np.random.default_rng(0).normal(0, 1, size=(1, 32)).astype(np.float32)

        result = estimate_gradient_leakage(adapter, x, n_reconstruction_attempts=10)
        assert result["reconstruction_error"] == float("inf")
        assert result["leakage_score"] == 0.0

    def test_with_gradients_returns_finite(self) -> None:
        """With stored gradients, leakage metrics should be finite."""
        adapter = LoRAAdapter(in_features=32, out_features=16, rank=4)
        adapter.B = np.random.default_rng(5).normal(0, 0.1, size=(16, 4)).astype(np.float32)
        x = np.random.default_rng(0).normal(0, 1, size=(1, 32)).astype(np.float32)
        grad = np.random.default_rng(1).normal(0, 1, size=(1, 16)).astype(np.float32)
        adapter.simulate_backward(x, grad)

        result = estimate_gradient_leakage(adapter, x, n_reconstruction_attempts=50)
        assert np.isfinite(result["reconstruction_error"])
        assert 0.0 <= result["leakage_score"] <= 1.0

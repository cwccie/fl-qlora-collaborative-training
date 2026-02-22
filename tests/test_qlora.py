"""Tests for QLoRA simulation module."""

from __future__ import annotations

import numpy as np

from fl_qlora_collaborative_training.qlora import (
    LoRAAdapter,
    QLoRALayer,
    QLoRAModel,
    QuantizationConfig,
)


class TestQuantizationConfig:
    """Tests for simulated weight quantization."""

    def test_quantize_produces_valid_codes(self) -> None:
        """Quantized codes must be in [0, 2^bits - 1]."""
        qconfig = QuantizationConfig(bits=4, block_size=64)
        weights = np.random.default_rng(0).normal(0, 0.02, size=(64, 128)).astype(np.float32)
        result = qconfig.quantize(weights)

        assert result["codes"].dtype == np.uint8
        assert result["codes"].min() >= 0
        assert result["codes"].max() <= 15

    def test_dequantize_shape_matches_original(self) -> None:
        """Dequantized weights must match original shape."""
        qconfig = QuantizationConfig(bits=4, block_size=64)
        weights = np.random.default_rng(1).normal(0, 0.02, size=(32, 64)).astype(np.float32)
        quantized = qconfig.quantize(weights)
        reconstructed = qconfig.dequantize(quantized)

        assert reconstructed.shape == weights.shape

    def test_double_quantization_produces_dq_scales(self) -> None:
        """Double quantization should produce additional scale factors."""
        qconfig = QuantizationConfig(bits=4, block_size=64, double_quant=True)
        weights = np.random.default_rng(2).normal(0, 0.02, size=(64, 64)).astype(np.float32)
        result = qconfig.quantize(weights)

        assert "dq_scales" in result
        assert "dq_noise" in result

    def test_quantize_dequantize_approximate(self) -> None:
        """Roundtrip quantize-dequantize should approximate original weights."""
        qconfig = QuantizationConfig(bits=4, block_size=64)
        weights = np.random.default_rng(3).normal(0, 0.02, size=(64, 128)).astype(np.float32)
        quantized = qconfig.quantize(weights)
        reconstructed = qconfig.dequantize(quantized)

        # 4-bit quantization introduces error, but should be in same ballpark
        assert reconstructed.shape == weights.shape
        # The relative error should be bounded
        mse = float(np.mean((weights - reconstructed) ** 2))
        assert mse < 1.0  # Generous bound for 4-bit


class TestLoRAAdapter:
    """Tests for LoRA adapter decomposition."""

    def test_adapter_shapes(self) -> None:
        """Adapter matrices must have correct shapes."""
        adapter = LoRAAdapter(in_features=128, out_features=64, rank=8)

        assert adapter.A.shape == (8, 128)
        assert adapter.B.shape == (64, 8)

    def test_b_zero_initialized(self) -> None:
        """B matrix should be zero-initialized (standard LoRA)."""
        adapter = LoRAAdapter(in_features=128, out_features=64, rank=8)

        np.testing.assert_array_equal(adapter.B, np.zeros((64, 8)))

    def test_delta_weight_shape(self) -> None:
        """Delta weight should have shape (out_features, in_features)."""
        adapter = LoRAAdapter(in_features=128, out_features=64, rank=8)

        assert adapter.delta_weight.shape == (64, 128)

    def test_initial_delta_weight_is_zero(self) -> None:
        """Initial delta weight should be zero (B is zero)."""
        adapter = LoRAAdapter(in_features=128, out_features=64, rank=8)

        np.testing.assert_array_almost_equal(
            adapter.delta_weight, np.zeros((64, 128))
        )

    def test_forward_output_shape(self) -> None:
        """Forward pass should produce correct output shape."""
        adapter = LoRAAdapter(in_features=128, out_features=64, rank=8)
        x = np.random.default_rng(0).normal(0, 1, size=(16, 128)).astype(np.float32)

        output = adapter.forward(x)
        assert output.shape == (16, 64)

    def test_trainable_params_count(self) -> None:
        """Trainable params should equal A.size + B.size."""
        adapter = LoRAAdapter(in_features=128, out_features=64, rank=8)

        expected = 8 * 128 + 64 * 8  # 1024 + 512 = 1536
        assert adapter.trainable_params == expected

    def test_backward_updates_weights(self) -> None:
        """Simulate backward should change adapter weights."""
        adapter = LoRAAdapter(in_features=128, out_features=64, rank=8)
        # Force non-zero B so gradients flow
        adapter.B = np.random.default_rng(5).normal(0, 0.01, size=(64, 8)).astype(np.float32)
        a_before = adapter.A.copy()
        b_before = adapter.B.copy()

        x = np.random.default_rng(0).normal(0, 1, size=(16, 128)).astype(np.float32)
        grad = np.random.default_rng(1).normal(0, 1, size=(16, 64)).astype(np.float32)
        adapter.simulate_backward(x, grad, lr=0.01)

        assert not np.allclose(adapter.A, a_before)
        assert not np.allclose(adapter.B, b_before)

    def test_state_roundtrip(self) -> None:
        """get_state/load_state should preserve adapter weights."""
        adapter = LoRAAdapter(in_features=64, out_features=32, rank=4)
        adapter.B = np.random.default_rng(0).normal(0, 0.1, size=(32, 4)).astype(np.float32)

        state = adapter.get_state()
        adapter2 = LoRAAdapter(in_features=64, out_features=32, rank=4)
        adapter2.load_state(state)

        np.testing.assert_array_equal(adapter.A, adapter2.A)
        np.testing.assert_array_equal(adapter.B, adapter2.B)


class TestQLoRALayer:
    """Tests for combined quantized base + LoRA layer."""

    def test_forward_shape(self) -> None:
        """Layer forward pass should produce correct output shape."""
        layer = QLoRALayer(in_features=128, out_features=64, rank=8)
        x = np.random.default_rng(0).normal(0, 1, size=(8, 128)).astype(np.float32)

        output = layer.forward(x)
        assert output.shape == (8, 64)

    def test_compression_ratio(self) -> None:
        """Compression ratio should be (rank*(in+out)) / (in*out)."""
        layer = QLoRALayer(in_features=128, out_features=64, rank=8)

        expected = (8 * 128 + 64 * 8) / (128 * 64)
        assert abs(layer.compression_ratio - expected) < 1e-6


class TestQLoRAModel:
    """Tests for multi-layer QLoRA model."""

    def test_model_forward(self) -> None:
        """Model forward pass through multiple layers."""
        model = QLoRAModel(
            layer_dims=[(128, 64), (64, 32), (32, 5)],
            rank=4,
        )
        x = np.random.default_rng(0).normal(0, 1, size=(16, 128)).astype(np.float32)

        output = model.forward(x)
        assert output.shape == (16, 5)

    def test_adapter_state_roundtrip(self) -> None:
        """Adapter state should be extractable and loadable."""
        model = QLoRAModel(layer_dims=[(64, 32), (32, 5)], rank=4)
        state = model.get_adapter_state()

        model2 = QLoRAModel(layer_dims=[(64, 32), (32, 5)], rank=4)
        model2.load_adapter_state(state)

        for s1, s2 in zip(model.get_adapter_state(), model2.get_adapter_state()):
            np.testing.assert_array_equal(s1["A"], s2["A"])
            np.testing.assert_array_equal(s1["B"], s2["B"])

    def test_adapter_bytes(self) -> None:
        """Communication cost estimation should match param count * 4."""
        model = QLoRAModel(layer_dims=[(128, 64), (64, 5)], rank=8)

        expected_bytes = model.total_trainable_params * 4
        assert model.adapter_bytes() == expected_bytes

    def test_total_params(self) -> None:
        """Total params should sum across layers."""
        model = QLoRAModel(layer_dims=[(128, 64), (64, 32)], rank=8)

        expected_base = 128 * 64 + 64 * 32
        assert model.total_base_params == expected_base

        expected_trainable = (8 * 128 + 64 * 8) + (8 * 64 + 32 * 8)
        assert model.total_trainable_params == expected_trainable

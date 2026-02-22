"""QLoRA simulation module.

Simulates quantized LoRA adapter training with 4-bit base model weight
quantization and low-rank adapter decomposition. No actual LLM is loaded;
all forward and backward passes operate on random matrices of realistic
shape to model the computational and communication characteristics of
QLoRA fine-tuning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class QuantizationConfig:
    """Configuration for simulated weight quantization."""

    bits: int = 4
    block_size: int = 64
    double_quant: bool = True

    def quantize(self, weights: np.ndarray) -> dict[str, Any]:
        """Simulate NF4 quantization of a weight matrix.

        Returns a dictionary containing the quantized representation
        (int8 codes, scale factors, and optional double-quantization
        scales) along with shape metadata for dequantization.
        """
        rng = np.random.default_rng(42)
        flat = weights.flatten()
        total_elements = flat.size

        # Pad flat array to be divisible by block_size
        remainder = total_elements % self.block_size
        if remainder != 0:
            pad_size = self.block_size - remainder
            flat = np.pad(flat, (0, pad_size))

        n_blocks = flat.size // self.block_size
        blocks = flat.reshape(n_blocks, self.block_size)

        # Compute per-block absmax scales
        scales = np.max(np.abs(blocks), axis=1).astype(np.float32)
        scales = np.where(scales == 0, 1.0, scales)

        # Quantize to int codes in [0, 2^bits - 1]
        max_val = (1 << self.bits) - 1
        normalized = blocks / scales[:, None]
        codes = np.clip(np.round((normalized + 1.0) * max_val / 2.0), 0, max_val).astype(
            np.uint8
        )

        result: dict[str, Any] = {
            "codes": codes,
            "scales": scales,
            "shape": weights.shape,
            "total_elements": total_elements,
            "bits": self.bits,
            "block_size": self.block_size,
        }

        if self.double_quant:
            dq_group = max(1, n_blocks // 8) if n_blocks > 8 else 1
            n_dq_groups = max(1, (n_blocks + dq_group - 1) // dq_group)
            dq_scales = np.zeros(n_dq_groups, dtype=np.float32)
            for g in range(n_dq_groups):
                start = g * dq_group
                end = min(start + dq_group, n_blocks)
                dq_scales[g] = np.max(np.abs(scales[start:end]))
            result["dq_scales"] = dq_scales
            result["dq_noise"] = rng.normal(0, 0.001, size=dq_scales.shape).astype(np.float32)

        return result

    def dequantize(self, quantized: dict[str, Any]) -> np.ndarray:
        """Reconstruct approximate float weights from quantized representation."""
        codes = quantized["codes"]
        scales = quantized["scales"]
        bits = quantized["bits"]
        max_val = (1 << bits) - 1
        total_elements = quantized["total_elements"]

        normalized = (codes.astype(np.float32) * 2.0 / max_val) - 1.0
        reconstructed = normalized * scales[:, None]
        flat = reconstructed.flatten()
        return flat[:total_elements].reshape(quantized["shape"])


@dataclass
class LoRAAdapter:
    """Low-rank adapter decomposition for a single weight matrix.

    Represents the LoRA factorization W' = W + (alpha/r) * B @ A,
    where A has shape (rank, in_features) and B has shape
    (out_features, rank). Only A and B are trainable.
    """

    in_features: int
    out_features: int
    rank: int = 8
    alpha: float = 16.0
    A: np.ndarray = field(init=False)
    B: np.ndarray = field(init=False)
    _grad_A: np.ndarray | None = field(default=None, init=False, repr=False)
    _grad_B: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng()
        # Kaiming initialization for A, zero init for B (standard LoRA)
        self.A = rng.normal(0, 1.0 / np.sqrt(self.rank), size=(self.rank, self.in_features)).astype(
            np.float32
        )
        self.B = np.zeros((self.out_features, self.rank), dtype=np.float32)

    @property
    def scaling(self) -> float:
        """LoRA scaling factor alpha/r."""
        return self.alpha / self.rank

    @property
    def delta_weight(self) -> np.ndarray:
        """Compute the low-rank weight update: scaling * B @ A."""
        return self.scaling * (self.B @ self.A)

    @property
    def trainable_params(self) -> int:
        """Number of trainable parameters in this adapter."""
        return self.A.size + self.B.size

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Compute LoRA forward pass: x @ A^T @ B^T * scaling."""
        return (x @ self.A.T @ self.B.T) * self.scaling

    def simulate_backward(
        self, x: np.ndarray, grad_output: np.ndarray, lr: float = 1e-4
    ) -> None:
        """Simulate gradient computation and weight update for one step.

        Computes approximate gradients for A and B from the upstream
        gradient signal, then applies a single SGD step.
        """
        # grad_B = grad_output^T @ (x @ A^T) * scaling
        h = x @ self.A.T  # (batch, rank)
        grad_B = (grad_output.T @ h) * self.scaling
        # grad_A = (B^T @ grad_output^T) @ x * scaling
        grad_A = (self.B.T @ grad_output.T @ x) * self.scaling

        self._grad_A = grad_A.astype(np.float32)
        self._grad_B = grad_B.astype(np.float32)

        # SGD update
        self.A -= lr * self._grad_A
        self.B -= lr * self._grad_B

    def get_state(self) -> dict[str, np.ndarray]:
        """Return adapter state as a serializable dictionary."""
        return {"A": self.A.copy(), "B": self.B.copy()}

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        """Load adapter state from a dictionary."""
        self.A = state["A"].copy()
        self.B = state["B"].copy()


@dataclass
class QLoRALayer:
    """A single QLoRA layer combining a frozen quantized base weight
    with a trainable LoRA adapter.

    The effective weight is: dequant(W_q) + scaling * B @ A
    Only the LoRA adapter parameters (A, B) are updated during training.
    """

    in_features: int
    out_features: int
    rank: int = 8
    alpha: float = 16.0
    quant_config: QuantizationConfig = field(default_factory=QuantizationConfig)
    adapter: LoRAAdapter = field(init=False)
    _quantized_base: dict[str, Any] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(0)
        base_weight = rng.normal(0, 0.02, size=(self.out_features, self.in_features)).astype(
            np.float32
        )
        self._quantized_base = self.quant_config.quantize(base_weight)
        self.adapter = LoRAAdapter(
            in_features=self.in_features,
            out_features=self.out_features,
            rank=self.rank,
            alpha=self.alpha,
        )

    @property
    def effective_weight(self) -> np.ndarray:
        """Compute the full effective weight: dequant(base) + LoRA delta."""
        base = self.quant_config.dequantize(self._quantized_base)
        return base + self.adapter.delta_weight

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass through the QLoRA layer."""
        base = self.quant_config.dequantize(self._quantized_base)
        base_out = x @ base.T
        lora_out = self.adapter.forward(x)
        return base_out + lora_out

    def train_step(
        self, x: np.ndarray, grad_output: np.ndarray, lr: float = 1e-4
    ) -> None:
        """Execute one training step, updating only the LoRA adapter."""
        self.adapter.simulate_backward(x, grad_output, lr=lr)

    @property
    def compression_ratio(self) -> float:
        """Ratio of trainable parameters to total base weight parameters."""
        base_params = self.in_features * self.out_features
        return self.adapter.trainable_params / base_params


@dataclass
class QLoRAModel:
    """Simulated multi-layer QLoRA model for federated training experiments.

    Each layer is a QLoRA layer with a frozen quantized base and a
    trainable LoRA adapter. Only adapter weights are communicated
    during federated rounds.
    """

    layer_dims: list[tuple[int, int]]
    rank: int = 8
    alpha: float = 16.0
    layers: list[QLoRALayer] = field(init=False)

    def __post_init__(self) -> None:
        self.layers = [
            QLoRALayer(
                in_features=in_f,
                out_features=out_f,
                rank=self.rank,
                alpha=self.alpha,
            )
            for in_f, out_f in self.layer_dims
        ]

    @property
    def total_trainable_params(self) -> int:
        """Total trainable parameters across all adapter layers."""
        return sum(layer.adapter.trainable_params for layer in self.layers)

    @property
    def total_base_params(self) -> int:
        """Total frozen base model parameters."""
        return sum(d[0] * d[1] for d in self.layer_dims)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass through all layers with ReLU activations."""
        h = x
        for i, layer in enumerate(self.layers):
            h = layer.forward(h)
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0)  # ReLU
        return h

    def get_adapter_state(self) -> list[dict[str, np.ndarray]]:
        """Extract all adapter states for federated communication."""
        return [layer.adapter.get_state() for layer in self.layers]

    def load_adapter_state(self, states: list[dict[str, np.ndarray]]) -> None:
        """Load adapter states (e.g., from federated aggregation)."""
        for layer, state in zip(self.layers, states):
            layer.adapter.load_state(state)

    def adapter_bytes(self) -> int:
        """Estimate communication cost in bytes (float32)."""
        return self.total_trainable_params * 4

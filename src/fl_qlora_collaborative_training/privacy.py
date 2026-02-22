"""Privacy analysis module for federated QLoRA.

Analyzes information leakage through LoRA adapter gradients and
implements differential privacy mechanisms for adapter updates.
Provides tools to measure and bound privacy loss across federated
training rounds.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from fl_qlora_collaborative_training.qlora import LoRAAdapter

logger = logging.getLogger(__name__)


@dataclass
class DPConfig:
    """Differential privacy configuration for adapter updates."""

    epsilon: float = 1.0
    delta: float = 1e-5
    max_grad_norm: float = 1.0
    noise_multiplier: float | None = None
    mechanism: str = "gaussian"  # "gaussian" or "laplace"

    def __post_init__(self) -> None:
        if self.noise_multiplier is None:
            # Calibrate noise multiplier from epsilon/delta for Gaussian mechanism
            # Using the analytic Gaussian mechanism formula (simplified)
            self.noise_multiplier = np.sqrt(2 * np.log(1.25 / self.delta)) / self.epsilon


@dataclass
class PrivacyAccountant:
    """Tracks cumulative privacy budget spent across federated rounds.

    Uses Renyi Differential Privacy (RDP) composition for tighter
    privacy accounting than naive composition.
    """

    dp_config: DPConfig
    _rdp_orders: np.ndarray = field(init=False)
    _rdp_epsilon: np.ndarray = field(init=False)
    _steps: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self._rdp_orders = np.array(
            [1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 128, 256],
            dtype=np.float64,
        )
        self._rdp_epsilon = np.zeros_like(self._rdp_orders)

    def step(self, sampling_rate: float = 1.0) -> None:
        """Account for one DP-SGD step or one federated round.

        Args:
            sampling_rate: Fraction of data sampled (Poisson subsampling).
        """
        sigma = self.dp_config.noise_multiplier
        if sigma is None or sigma <= 0:
            return

        # RDP of the Gaussian mechanism
        for i, alpha in enumerate(self._rdp_orders):
            if alpha <= 1:
                continue
            rdp_single = alpha / (2.0 * sigma**2)

            # Subsampled RDP (simplified upper bound)
            if sampling_rate < 1.0:
                rdp_single = min(
                    rdp_single,
                    np.log(1 + sampling_rate * (np.exp(rdp_single) - 1)) / (alpha - 1),
                )

            self._rdp_epsilon[i] += rdp_single

        self._steps += 1

    def get_epsilon(self, delta: float | None = None) -> float:
        """Convert accumulated RDP epsilon to (epsilon, delta)-DP.

        Returns the tightest epsilon across all RDP orders for the
        given delta.
        """
        if delta is None:
            delta = self.dp_config.delta

        epsilons = []
        for alpha, rdp_eps in zip(self._rdp_orders, self._rdp_epsilon):
            if alpha <= 1:
                continue
            eps = rdp_eps - (np.log(delta) + np.log(alpha - 1)) / (alpha - 1) + np.log(
                1 - 1.0 / alpha
            )
            epsilons.append(max(0.0, float(eps)))

        return min(epsilons) if epsilons else float("inf")

    @property
    def total_steps(self) -> int:
        """Total number of accounted DP steps."""
        return self._steps

    def privacy_report(self) -> dict[str, float]:
        """Generate a summary of current privacy expenditure."""
        eps = self.get_epsilon()
        return {
            "epsilon": eps,
            "delta": self.dp_config.delta,
            "noise_multiplier": self.dp_config.noise_multiplier or 0.0,
            "max_grad_norm": self.dp_config.max_grad_norm,
            "total_steps": float(self._steps),
            "mechanism": self.dp_config.mechanism,
        }


def clip_adapter_update(
    adapter_state: dict[str, np.ndarray],
    reference_state: dict[str, np.ndarray],
    max_norm: float,
) -> tuple[dict[str, np.ndarray], float]:
    """Clip the adapter update (delta from reference) to a maximum L2 norm.

    Args:
        adapter_state: Current adapter state after local training.
        reference_state: Adapter state before local training (global state).
        max_norm: Maximum L2 norm for the update.

    Returns:
        Tuple of (clipped state, actual norm before clipping).
    """
    delta_A = adapter_state["A"] - reference_state["A"]
    delta_B = adapter_state["B"] - reference_state["B"]

    flat_delta = np.concatenate([delta_A.flatten(), delta_B.flatten()])
    actual_norm = float(np.linalg.norm(flat_delta))

    if actual_norm > max_norm:
        scale = max_norm / actual_norm
        delta_A *= scale
        delta_B *= scale

    clipped = {
        "A": reference_state["A"] + delta_A,
        "B": reference_state["B"] + delta_B,
    }
    return clipped, actual_norm


def add_dp_noise(
    adapter_state: dict[str, np.ndarray],
    dp_config: DPConfig,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Add calibrated DP noise to an adapter state.

    Args:
        adapter_state: Adapter parameters to protect.
        dp_config: Differential privacy configuration.
        rng: Random number generator for reproducibility.

    Returns:
        Noised adapter state.
    """
    if rng is None:
        rng = np.random.default_rng()

    sigma = (dp_config.noise_multiplier or 0.0) * dp_config.max_grad_norm
    noised: dict[str, np.ndarray] = {}

    for key in ("A", "B"):
        param = adapter_state[key]
        if dp_config.mechanism == "gaussian":
            noise = rng.normal(0, sigma, size=param.shape).astype(param.dtype)
        elif dp_config.mechanism == "laplace":
            noise = rng.laplace(0, sigma / np.sqrt(2), size=param.shape).astype(param.dtype)
        else:
            noise = np.zeros_like(param)
        noised[key] = param + noise

    return noised


def apply_dp_to_adapter_states(
    adapter_states: list[dict[str, np.ndarray]],
    reference_states: list[dict[str, np.ndarray]],
    dp_config: DPConfig,
    rng: np.random.Generator | None = None,
) -> tuple[list[dict[str, np.ndarray]], list[float]]:
    """Apply DP (clip + noise) to all layers of an adapter state.

    Args:
        adapter_states: Per-layer adapter states after local training.
        reference_states: Per-layer adapter states before local training.
        dp_config: DP configuration.
        rng: Random generator.

    Returns:
        Tuple of (DP-protected states, per-layer norms before clipping).
    """
    if rng is None:
        rng = np.random.default_rng()

    protected: list[dict[str, np.ndarray]] = []
    norms: list[float] = []

    for state, ref in zip(adapter_states, reference_states):
        clipped, norm = clip_adapter_update(state, ref, dp_config.max_grad_norm)
        noised = add_dp_noise(clipped, dp_config, rng)
        protected.append(noised)
        norms.append(norm)

    return protected, norms


def estimate_gradient_leakage(
    adapter: LoRAAdapter,
    x_sample: np.ndarray,
    n_reconstruction_attempts: int = 100,
) -> dict[str, float]:
    """Estimate information leakage from adapter gradients.

    Simulates a gradient inversion attack by attempting to reconstruct
    the input sample from observed adapter gradients. Reports the
    reconstruction error as a proxy for leakage.

    This is a simplified simulation -- real gradient inversion attacks
    are more sophisticated but computationally expensive.

    Args:
        adapter: The LoRA adapter with stored gradients.
        x_sample: The actual input sample (ground truth).
        n_reconstruction_attempts: Number of random reconstruction attempts.

    Returns:
        Dictionary with leakage metrics.
    """
    rng = np.random.default_rng(42)

    if adapter._grad_A is None or adapter._grad_B is None:
        return {
            "reconstruction_error": float("inf"),
            "normalized_error": float("inf"),
            "leakage_score": 0.0,
        }

    # Attempt reconstruction: find x that produces similar gradients
    best_error = float("inf")
    x_norm = float(np.linalg.norm(x_sample))

    for _ in range(n_reconstruction_attempts):
        x_guess = rng.normal(0, 1, size=x_sample.shape).astype(np.float32)
        # Scale guess to similar magnitude
        x_guess *= x_norm / (float(np.linalg.norm(x_guess)) + 1e-10)

        # Compute what gradients would look like with this guess
        h_guess = x_guess @ adapter.A.T
        grad_B_guess = h_guess.T @ np.ones((1, adapter.B.shape[0]))
        error = float(np.linalg.norm(grad_B_guess.flatten() - adapter._grad_B.flatten()))

        if error < best_error:
            best_error = error

    normalized_error = best_error / (x_norm + 1e-10)

    # Leakage score: 1.0 means perfect reconstruction, 0.0 means no leakage
    leakage_score = max(0.0, 1.0 - normalized_error)

    return {
        "reconstruction_error": best_error,
        "normalized_error": normalized_error,
        "leakage_score": leakage_score,
    }

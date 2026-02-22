"""Synthetic security data generation for multi-organization simulation.

Generates realistic mock training data representing different security
data distributions across organizations: SOC logs, threat intelligence
reports, and vulnerability scan results. Each distribution has distinct
feature patterns to simulate non-IID data heterogeneity.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np


class SecurityDomain(Enum):
    """Security data distribution types for simulated organizations."""

    SOC_LOGS = "soc_logs"
    THREAT_REPORTS = "threat_reports"
    VULN_SCANS = "vuln_scans"
    INCIDENT_RESPONSE = "incident_response"
    NETWORK_TELEMETRY = "network_telemetry"


# Feature semantics (simulated):
# Indices 0-15:  log frequency features (high for SOC)
# Indices 16-31: NLP embedding features (high for threat reports)
# Indices 32-47: CVSS/vulnerability features (high for vuln scans)
# Indices 48-63: timeline/IR features (high for incident response)
# Indices 64-79: packet/flow features (high for network telemetry)
# Indices 80-127: shared/general security features

FEATURE_DIM = 128
NUM_CLASSES = 5  # benign, low, medium, high, critical


@dataclass
class SecurityDataConfig:
    """Configuration for synthetic security data generation."""

    n_samples: int = 500
    feature_dim: int = FEATURE_DIM
    num_classes: int = NUM_CLASSES
    noise_scale: float = 0.3
    class_imbalance: float = 0.0  # 0 = balanced, higher = more imbalanced
    seed: int | None = None


def _domain_feature_mask(domain: SecurityDomain) -> np.ndarray:
    """Return a feature importance mask for a given security domain.

    Each domain emphasizes different feature indices, simulating
    non-IID data distributions across organizations.
    """
    mask = np.ones(FEATURE_DIM, dtype=np.float32) * 0.1

    domain_ranges: dict[SecurityDomain, tuple[int, int]] = {
        SecurityDomain.SOC_LOGS: (0, 16),
        SecurityDomain.THREAT_REPORTS: (16, 32),
        SecurityDomain.VULN_SCANS: (32, 48),
        SecurityDomain.INCIDENT_RESPONSE: (48, 64),
        SecurityDomain.NETWORK_TELEMETRY: (64, 80),
    }

    start, end = domain_ranges[domain]
    mask[start:end] = 1.0
    # Shared features always have moderate importance
    mask[80:] = 0.5

    return mask


def _generate_class_weights(
    num_classes: int, imbalance: float, rng: np.random.Generator
) -> np.ndarray:
    """Generate class probability weights with configurable imbalance."""
    if imbalance <= 0:
        return np.ones(num_classes) / num_classes

    weights = rng.dirichlet(np.ones(num_classes) * (1.0 / (imbalance + 0.1)))
    return weights / weights.sum()


def generate_org_data(
    domain: SecurityDomain,
    config: SecurityDataConfig | None = None,
) -> dict[str, np.ndarray]:
    """Generate synthetic security data for one organization.

    The data simulates features extracted from the organization's
    security domain, with domain-specific feature importance patterns
    and configurable noise.

    Returns:
        Dictionary with 'train_x', 'train_y', 'val_x', 'val_y' arrays.
    """
    if config is None:
        config = SecurityDataConfig()

    rng = np.random.default_rng(config.seed)

    mask = _domain_feature_mask(domain)
    class_weights = _generate_class_weights(config.num_classes, config.class_imbalance, rng)

    # Generate feature vectors
    x = rng.normal(0, 1, size=(config.n_samples, config.feature_dim)).astype(np.float32)
    x *= mask[None, :]  # Apply domain-specific feature masking

    # Generate labels based on a hidden linear decision boundary
    # (simulates the "true" security classification function)
    true_weights = rng.normal(0, 1, size=(config.feature_dim, config.num_classes)).astype(
        np.float32
    )
    true_weights *= mask[:, None]  # Decision boundary also domain-specific

    logits = x @ true_weights
    logits += rng.normal(0, config.noise_scale, size=logits.shape).astype(np.float32)

    # Apply class imbalance by adjusting logit biases
    if config.class_imbalance > 0:
        bias = np.log(class_weights + 1e-10)
        logits += bias[None, :]

    # Convert to one-hot targets via softmax
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    labels = np.argmax(probs, axis=1)
    y = np.eye(config.num_classes, dtype=np.float32)[labels]

    # Train/val split (80/20)
    split_idx = int(0.8 * config.n_samples)
    return {
        "train_x": x[:split_idx],
        "train_y": y[:split_idx],
        "val_x": x[split_idx:],
        "val_y": y[split_idx:],
    }


def generate_multi_org_data(
    org_configs: list[dict[str, Any]] | None = None,
    global_seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Generate data for multiple organizations with heterogeneous distributions.

    Args:
        org_configs: List of dicts with 'name', 'domain', and optional
                     'n_samples', 'noise_scale', 'class_imbalance'.
                     If None, uses a default 5-org configuration.
        global_seed: Base seed for reproducibility.

    Returns:
        Tuple of (org_data_list, test_data) where org_data_list contains
        per-org data dicts and test_data is a combined held-out test set.
    """
    if org_configs is None:
        org_configs = [
            {"name": "MegaCorp SOC", "domain": SecurityDomain.SOC_LOGS, "n_samples": 600},
            {"name": "ThreatWatch", "domain": SecurityDomain.THREAT_REPORTS, "n_samples": 400},
            {"name": "VulnScan Inc", "domain": SecurityDomain.VULN_SCANS, "n_samples": 500},
            {"name": "IR Partners", "domain": SecurityDomain.INCIDENT_RESPONSE, "n_samples": 350},
            {"name": "NetGuard", "domain": SecurityDomain.NETWORK_TELEMETRY, "n_samples": 450},
        ]

    orgs_data: list[dict[str, Any]] = []
    all_test_x: list[np.ndarray] = []
    all_test_y: list[np.ndarray] = []

    for i, oc in enumerate(org_configs):
        cfg = SecurityDataConfig(
            n_samples=oc.get("n_samples", 500),
            noise_scale=oc.get("noise_scale", 0.3),
            class_imbalance=oc.get("class_imbalance", 0.0),
            seed=global_seed + i,
        )
        data = generate_org_data(oc["domain"], cfg)
        orgs_data.append({
            "name": oc["name"],
            "domain": oc["domain"],
            "train_x": data["train_x"],
            "train_y": data["train_y"],
            "val_x": data["val_x"],
            "val_y": data["val_y"],
        })
        all_test_x.append(data["val_x"])
        all_test_y.append(data["val_y"])

    test_data = {
        "test_x": np.concatenate(all_test_x, axis=0),
        "test_y": np.concatenate(all_test_y, axis=0),
    }

    return orgs_data, test_data


def compute_data_heterogeneity(
    orgs_data: list[dict[str, Any]],
) -> dict[str, float]:
    """Compute metrics quantifying data heterogeneity across organizations.

    Returns:
        Dictionary with heterogeneity metrics:
        - 'feature_divergence': Average pairwise L2 distance of feature means.
        - 'label_divergence': Average KL divergence of label distributions.
        - 'n_orgs': Number of organizations.
    """
    n_orgs = len(orgs_data)
    if n_orgs < 2:
        return {"feature_divergence": 0.0, "label_divergence": 0.0, "n_orgs": n_orgs}

    # Feature means
    feat_means = [np.mean(od["train_x"], axis=0) for od in orgs_data]
    feat_div = 0.0
    pairs = 0
    for i in range(n_orgs):
        for j in range(i + 1, n_orgs):
            feat_div += float(np.linalg.norm(feat_means[i] - feat_means[j]))
            pairs += 1
    feat_div /= max(pairs, 1)

    # Label distributions (from one-hot targets)
    label_dists = []
    for od in orgs_data:
        dist = np.mean(od["train_y"], axis=0)
        dist = dist / (dist.sum() + 1e-10)
        label_dists.append(dist)

    # Average pairwise KL divergence
    kl_div = 0.0
    pairs = 0
    for i in range(n_orgs):
        for j in range(i + 1, n_orgs):
            p = label_dists[i] + 1e-10
            q = label_dists[j] + 1e-10
            kl_div += float(np.sum(p * np.log(p / q)))
            pairs += 1
    kl_div /= max(pairs, 1)

    return {
        "feature_divergence": feat_div,
        "label_divergence": kl_div,
        "n_orgs": n_orgs,
    }

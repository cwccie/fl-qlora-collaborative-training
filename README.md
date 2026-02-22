# Federated QLoRA: Collaborative LLM Fine-Tuning Without Sharing Raw Data

Multi-organization collaborative fine-tuning of large language models using
quantized LoRA adapters in a federated learning framework. Organizations
train locally on private security data and share only lightweight adapter
parameters -- never raw data.

## Problem Statement

Organizations handling sensitive security data (SOC logs, threat intelligence,
vulnerability scans) need fine-tuned LLMs for classification and triage. However:

- **Data silos**: Regulatory and operational constraints prevent pooling raw data.
- **Model size**: Full LLM fine-tuning is prohibitively expensive for most organizations.
- **Privacy risk**: Even gradient-based collaboration can leak training data.

Federated QLoRA addresses all three by combining:

1. **QLoRA** (quantized low-rank adaptation) to reduce trainable parameters by 99%+.
2. **Federated averaging** to merge adapter updates without centralizing data.
3. **Differential privacy** on adapter gradients to bound information leakage.

## Architecture

```
+------------------------------------------------------------------+
|                     FEDERATED QLORA SYSTEM                       |
+------------------------------------------------------------------+
|                                                                  |
|  +------------------+  +------------------+  +----------------+  |
|  | Organization 1   |  | Organization 2   |  | Organization N |  |
|  | (SOC Logs)       |  | (Threat Reports) |  | (Vuln Scans)   |  |
|  |                  |  |                  |  |                |  |
|  | +==============+ |  | +==============+ |  | +============+ |  |
|  | | Private Data | |  | | Private Data | |  | |Private Data| |  |
|  | | (NEVER sent) | |  | | (NEVER sent) | |  | |(NEVER sent)| |  |
|  | +==============+ |  | +==============+ |  | +============+ |  |
|  |        |         |  |        |         |  |       |        |  |
|  |        v         |  |        v         |  |       v        |  |
|  | +--------------+ |  | +--------------+ |  | +----------+  |  |
|  | |Frozen 4-bit  | |  | |Frozen 4-bit  | |  | |Frozen    |  |  |
|  | |Base Model    | |  | |Base Model    | |  | |4-bit Base|  |  |
|  | +--------------+ |  | +--------------+ |  | +----------+  |  |
|  | |LoRA Adapter  | |  | |LoRA Adapter  | |  | |LoRA      |  |  |
|  | |A (r x d_in)  | |  | |A (r x d_in)  | |  | |Adapter   |  |  |
|  | |B (d_out x r) | |  | |B (d_out x r) | |  | |A, B      |  |  |
|  | +--------------+ |  | +--------------+ |  | +----------+  |  |
|  |    |        ^    |  |    |        ^    |  |   |       ^   |  |
|  +----+--------+----+  +----+--------+----+  +---+-------+---+  |
|       |        |             |        |           |       |      |
|       v        |             v        |           v       |      |
|  +-----------------------------------------------------------+  |
|  |              FEDERATED AGGREGATION SERVER                  |  |
|  |                                                           |  |
|  |  1. Distribute global adapter state to participants       |  |
|  |  2. Collect locally-trained adapter updates (A, B only)   |  |
|  |  3. [Optional] Clip + add DP noise to updates            |  |
|  |  4. FedAvg: weighted average of adapter matrices          |  |
|  |  5. Broadcast merged adapter back to all participants     |  |
|  |                                                           |  |
|  |  Communication per round: ~r*(d_in+d_out)*4 bytes/org    |  |
|  |  (e.g., rank=8, 128+64 dims = 6.0 KB per layer per org) |  |
|  +-----------------------------------------------------------+  |
|                                                                  |
+------------------------------------------------------------------+
```

## Methodology

### QLoRA Simulation

- **Base model**: Simulated with random weight matrices quantized to NF4 (4-bit).
- **LoRA adapters**: Low-rank decomposition `W' = W_q + (alpha/r) * B @ A`.
- **Rank**: Configurable (default r=8). Only A and B matrices are trainable.
- **Quantization**: Block-wise absmax with optional double quantization.

### Federated Learning Protocol

1. Server initializes global adapter state.
2. Each round:
   - Server distributes global adapters to selected participants.
   - Each organization trains locally for E epochs on private data.
   - Organizations send updated adapter weights (not gradients, not data).
   - Server aggregates via FedAvg or Weighted FedAvg.
3. Repeat for T rounds.

### Privacy Mechanisms

- **Gradient clipping**: Per-update L2 norm clipping to bound sensitivity.
- **Gaussian/Laplace noise**: Calibrated DP noise added to adapter updates.
- **RDP accounting**: Renyi Differential Privacy for tight composition over rounds.
- **Gradient leakage estimation**: Simulated reconstruction attacks to quantify risk.

### Multi-Organization Simulation

Five security data domains with distinct feature distributions:

| Organization    | Domain             | Feature Emphasis      |
|-----------------|--------------------|-----------------------|
| MegaCorp SOC    | SOC Logs           | Log frequency (0-15)  |
| ThreatWatch     | Threat Reports     | NLP embeddings (16-31)|
| VulnScan Inc    | Vulnerability Scans| CVSS features (32-47) |
| IR Partners     | Incident Response  | Timeline data (48-63) |
| NetGuard        | Network Telemetry  | Flow features (64-79) |

## Results Summary

Three training strategies compared on security event classification (5 classes):

| Strategy            | Accuracy | Communication | Privacy    |
|---------------------|----------|---------------|------------|
| Local-only          | Baseline | 0 bytes       | Perfect    |
| Centralized (pool)  | Ceiling  | N/A           | None       |
| Federated QLoRA     | Near-ceiling | ~6 KB/layer/org/round | Configurable |

Key findings from simulation:

- **Federated QLoRA achieves near-centralized accuracy** while keeping all data local.
- **Communication cost is minimal**: adapter parameters are 99%+ smaller than full model weights.
- **Differential privacy is practical**: epsilon=2.0 maintains most of the accuracy gain with formal privacy guarantees.
- **Non-IID data hurts but does not break**: accuracy degrades gracefully with heterogeneity.
- **More participants generally help**: accuracy improves with federation size up to a plateau.

## Installation

```bash
pip install -e .
```

Requires Python 3.11+ and depends only on numpy and click.

## Usage

### Run Full Comparison

```bash
fl-qlora run --n-orgs 5 --n-rounds 20 --rank 8
```

### Run Analysis Experiments

```bash
# All analyses
fl-qlora analyze

# Specific experiments
fl-qlora analyze -e convergence -e heterogeneity

# With custom parameters
fl-qlora analyze -e scaling --n-rounds 15 --seed 123
```

### Generate Report

```bash
fl-qlora report --n-rounds 15
```

### Options

```
fl-qlora run [OPTIONS]
  --n-orgs        Number of simulated organizations (default: 5)
  --n-rounds      Federated training rounds (default: 20)
  --rank          LoRA rank (default: 8)
  --learning-rate Local SGD learning rate (default: 0.001)
  --dp-epsilon    Differential privacy epsilon (default: None = no DP)
  --seed          Random seed (default: 42)
  -o, --output    Write JSON results to file
  -v, --verbose   Debug logging
```

## Project Structure

```
fl-qlora-collaborative-training/
  src/fl_qlora_collaborative_training/
    __init__.py          Package metadata
    qlora.py             QLoRA simulation (quantization, LoRA adapters, model)
    federation.py        Federated server, organizations, FedAvg aggregation
    data.py              Synthetic security data generation (5 domains)
    privacy.py           Differential privacy, gradient clipping, leakage analysis
    evaluation.py        Three-way comparison (local, centralized, federated)
    analysis.py          Convergence, heterogeneity, scaling, privacy-utility
    cli.py               Click CLI entry point
  tests/
    test_qlora.py        Quantization, LoRA adapter, QLoRA layer/model tests
    test_federation.py   Organization, server, aggregation tests
    test_data.py         Data generation and heterogeneity tests
    test_privacy.py      DP config, accounting, clipping, noise tests
    test_evaluation.py   Training strategy comparison tests
    test_cli.py          CLI invocation tests
  .github/workflows/
    ci.yml               Python 3.11 CI (pytest + ruff)
  pyproject.toml         Hatchling build config
  LICENSE                MIT (Copyright 2026 Corey Wade)
  README.md              This file
```

## License

MIT License. Copyright (c) 2026 Corey Wade.

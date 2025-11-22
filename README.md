# CSC8370_25FullDemo

# Federated Learning with CNN: Three-Level Implementation

Progressive implementation of MNIST classification from centralized training to Byzantine-resilient federated learning.

## Overview

Three levels demonstrating the evolution from traditional centralized training to robust distributed learning:

- **Level 1**: Centralized CNN training
- **Level 2**: Federated learning with FedAvg
- **Level 3**: Robust federated learning with attack detection

## Installation

```bash
# Clone repository
git clone https://github.com/yourusername/federated-learning-mnist.git
cd federated-learning-mnist

# Install dependencies
pip install -r requirements.txt

# Or install manually
pip install torch torchvision numpy
```

Dataset automatically downloads on first run.

## Level 1: Centralized Learning

**Approach:**
- Traditional CNN training on complete MNIST dataset (60,000 samples)
- 10 epochs with Adam optimizer (LR=0.001)
- Cross-entropy loss

**Architecture:**
```
Input (28×28×1) → Conv2D(32) → ReLU → MaxPool
                → Conv2D(64) → ReLU → MaxPool
                → FC(128) → ReLU → FC(10)
```

**Run:**
```bash
python mnist_centralized.py
```

**Outcomes:**
- **Test Accuracy**: 99.18% (best), 98.85% (final)
- **Training Time**: 170.35 seconds
- **Target**: ≥98% ✓ Achieved

## Level 2: Federated Learning

**Approach:**
- FedAvg algorithm with 10 clients
- IID data distribution (6,000 samples per client)
- 10 communication rounds, 2 local epochs per round
- Weighted aggregation by data size

**Algorithm:**
```
for each round:
    1. Server broadcasts global model
    2. Clients train locally (2 epochs)
    3. Clients send updates to server
    4. Server aggregates using FedAvg: w = Σ(nₖ/n)·wₖ
```

**Run:**
```bash
python mnist_federated.py
```

**Outcomes:**
- **Global Test Accuracy**: 99.34%
- **Avg Client Accuracy**: 99.39%
- **Training Time**: 323.74 seconds
- **Status**: Matched centralized performance ✓

## Level 3: Robust Federated Learning

**Approach:**
- Federated learning with Byzantine attack detection
- Distance-based anomaly detection
- Client 0 turns malicious at Round 5
- Two attack types: Random noise & Scaled attacks

**Attack Mechanisms:**
1. **Random Attack**: Replaces parameters with Gaussian noise
2. **Scaled Attack**: Multiplies parameters by 10×

**Defense Strategy:**
```
1. Compute median of all client updates
2. Calculate Euclidean distance: d[k] = ||w[k] - median||
3. Detection threshold: T = mean(d) + 2·std(d)
4. Flag malicious if: d[k] > T
5. Reduce malicious weight to 10% in aggregation
```

**Run:**
```bash
python mnist_robust_federated.py
```

**Configuration (in code):**
```python
MALICIOUS_CLIENT_ID = 0
ATTACK_START_ROUND = 5
ATTACK_TYPE = 'random'  # or 'scaled'
AGGREGATION_METHOD = 'weighted_fedavg'
```

**Outcomes:**
- **Global Test Accuracy**: 99.09%
- **Attack Detection**: 100% (Client 0 detected)
- **Training Time**: 320.63 seconds
- **Target**: ≥95% ✓ Exceeded (99.09%)

## Results Summary

| Level | Method | Accuracy | Time | Status |
|-------|--------|----------|------|--------|
| 1 | Centralized | 99.18% | 170s | ✓ |
| 2 | Federated (FedAvg) | 99.34% | 324s | ✓ |
| 3 | Robust (w/ Attack) | 99.09% | 321s | ✓ |

**Key Findings:**
- Federated learning achieves **99.34%** accuracy (matches/exceeds centralized)
- Robust defense maintains **99.09%** despite malicious client
- **100%** attack detection rate
- Minimal overhead: ~150s additional time vs centralized

## Defense Methods

Three aggregation strategies available:

1. **Weighted FedAvg** (default): Reduces malicious weight to 10%
2. **Exclude Malicious**: Completely removes detected clients
3. **Trimmed Mean**: Removes top/bottom 10% per parameter

## Requirements

```
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.21.0
```

## File Structure

```
├── mnist_centralized.py          # Level 1
├── mnist_federated.py            # Level 2
├── mnist_robust_federated.py     # Level 3
├── requirements.txt
└── data/                         # Auto-downloaded
```


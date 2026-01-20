<div align="center">

# DeepSense

### A Hybrid Graph Neural Network Framework for Cancer Drug Response Prediction

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-2.4+-3C2179.svg)](https://pyg.org/)
[![Lightning](https://img.shields.io/badge/Lightning-2.1+-792ee5.svg)](https://lightning.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Paper](https://img.shields.io/badge/Paper-ICML%202025-green.svg)](paper/icml2025_deepsense.pdf)

[Features](#features) • [Installation](#installation) • [Quick Start](#quick-start) • [Architecture](#architecture) • [Results](#results) • [Citation](#citation)

</div>

---

## Overview

**DeepSense** is a state-of-the-art deep learning framework for predicting cancer drug response (pIC₅₀) by integrating molecular structure and multi-omics cell line data. It combines Message Passing Neural Networks (MPNNs) with Transformer attention for drug encoding, and Convolutional Neural Networks (CNNs) for cell line representation.

<div align="center">

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           DRUG ENCODER (φ_d)                                │
│  SMILES → Graph → EdgeNetwork → MPNN (4 steps, GRU) → Transformer → 64D    │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ├──────────────┐
                                      │              │
                                      ▼              ▼
                               ┌─────────────────────────┐
                               │      Concatenate        │
                               │        (128D)           │
                               └─────────────────────────┘
                                      │
                                      ▼              ▲
                                      │              │
┌─────────────────────────────────────────────────────────────────────────────┐
│                          CELL ENCODER (φ_c)                                 │
│  Multi-omics (16,501 genes × 4) → Conv2D(32) → Conv2D(64) → GAP → 64D      │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
                               ┌─────────────────────────┐
                               │   MLP (512 → 128 → 1)   │
                               └─────────────────────────┘
                                      │
                                      ▼
                                   pIC₅₀
```

</div>

## Features

- **Hybrid Architecture**: Combines GNNs for molecular graphs with CNNs for genomic data
- **Edge-Conditioned Message Passing**: Bond features transformed into message matrices
- **GRU State Updates**: Recurrent updates over 4 message passing steps
- **Transformer Attention**: 8-head self-attention for global molecular context
- **Multi-Omics Integration**: Gene expression, mutations, methylation, and CNV
- **Distributed Training**: Multi-GPU support with PyTorch DDP
- **Mixed Precision**: bfloat16 AMP for memory efficiency
- **Hardware Flexibility**: CUDA, Apple MPS (M1/M2/M3), and CPU support

## Results

Evaluated on the **GDSC dataset** (338,993 drug-cell line pairs):

| Metric | Value |
|--------|-------|
| **RMSE** | 0.617 |
| **MAE** | 0.461 |
| **Pearson r** | 0.831 |
| **Spearman ρ** | 0.806 |
| **R²** | 0.691 |

Training completed in **~17.5 minutes** on 8× NVIDIA H100 GPUs with throughput of **10,300 samples/sec**.

## Installation

### Prerequisites

- Python 3.10+
- CUDA 11.8+ (for GPU support) or Apple Silicon (MPS)

### From Source

```bash
# Clone the repository
git clone https://github.com/alikhalilli/deepsense.git
cd deepsense

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# or: .venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

### Dependencies

```
torch>=2.2.0
torch-geometric>=2.4.0
pytorch-lightning>=2.1.0
torchmetrics>=1.2.0
rdkit>=2023.09
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
scipy>=1.11.0
pyyaml>=6.0
tensorboard>=2.14.0
```

## Quick Start

### Training

```bash
# Single GPU training
python scripts/train_research.py --config configs/train_config.yaml

# Multi-GPU training (8 GPUs)
python scripts/train_h200.py --config configs/train_config_h100.yaml

# SLURM cluster submission
sbatch configs/train_h200_single.sbatch
```

### Inference

```python
from deepsense.models import DeepSense
from deepsense.config import DeepSenseConfig
import torch

# Load model
config = DeepSenseConfig()
model = DeepSense(config)
model.load_state_dict(torch.load("experiments/model_original/checkpoints/best.pt"))
model.eval()

# Predict
with torch.no_grad():
    pIC50 = model(
        x=atom_features,           # [num_atoms, 29]
        edge_index=edge_index,     # [2, num_bonds]
        edge_attr=bond_features,   # [num_bonds, 7]
        batch=batch,               # [num_atoms]
        cell_features=cell_data    # [batch_size, 16501, 4]
    )
```

### Configuration

Training parameters are defined in YAML config files:

```yaml
# configs/train_config.yaml
model:
  message_units: 64
  message_steps: 4
  attention_heads: 8
  dense_units: 512

training:
  batch_size: 256
  learning_rate: 0.001
  weight_decay: 0.01
  warmup_epochs: 5
  max_epochs: 100
  early_stopping_patience: 15
```

## Architecture

### Model Components

| Component | Input | Output | Parameters |
|-----------|-------|--------|------------|
| **Atom Featurizer** | RDKit Atom | 29D vector | - |
| **Bond Featurizer** | RDKit Bond | 7D vector | - |
| **Edge Network** | Bond (7D) | 29×29 matrix | 433K |
| **MPNN (4 steps)** | Atom (29D) | Atom (29D) | 5.1K |
| **Transformer** | Atoms (29D) | 64D | 33K |
| **Cell CNN** | 16501×4 | 64D | 9.0K |
| **MLP Head** | 128D | 1D | 66K |
| **Total** | - | - | **281,121** |

### Feature Encoding

**Atom Features (29D)**:
- Atom type: 13 categories (C, N, O, F, P, S, Cl, Br, I, H, Unknown, Self-loop, Virtual)
- Valence: 7 categories (0-6+)
- Hydrogen count: 5 categories (0-4+)
- Hybridization: 4 categories (SP, SP², SP³, Other)

**Bond Features (7D)**:
- Bond type: 4 categories (Single, Double, Triple, Aromatic)
- Conjugation: 2 categories (True, False)
- Self-loop: 1 category

**Cell Line Features (16,501 × 4)**:
- Gene expression (RNA-seq, log-normalized)
- Binary mutation indicators
- DNA methylation beta values
- Copy number variation states

## Project Structure

```
deepsense/
├── deepsense/                 # Core package
│   ├── config.py             # Configuration dataclasses
│   ├── models/               # Neural network modules
│   │   ├── deepsense.py     # Main model
│   │   ├── drug_encoder.py  # MPNN + Transformer
│   │   ├── cell_encoder.py  # CNN encoder
│   │   └── layers/          # Custom layers
│   ├── training/             # Training utilities
│   │   ├── lightning_module.py
│   │   ├── callbacks.py
│   │   └── metrics.py
│   └── utils/                # Utilities
│
├── configs/                   # Training configurations
│   ├── train_config.yaml
│   └── *.sbatch              # SLURM job scripts
│
├── scripts/                   # Entry points
│   ├── train_research.py
│   ├── train_h200.py
│   └── inference.py
│
├── paper/                     # ICML 2025 paper
│   ├── icml2025_deepsense.tex
│   └── figures/
│
├── docs/                      # Documentation
│   └── RESEARCH_REPORT.md
│
└── experiments/               # Saved results
    ├── model_original/
    └── model_sorted/
```

## Dataset

DeepSense is evaluated on the **Genomics of Drug Sensitivity in Cancer (GDSC)** dataset:

| Statistic | Value |
|-----------|-------|
| Total samples | 338,993 |
| Drugs | 406 |
| Cell lines | 985 |
| Genes | 16,501 |
| Omics modalities | 4 |

**Data splits**: Train (72.9%), Validation (17.1%), Test (10.0%)

> **Note**: The GDSC dataset must be downloaded separately due to size. See the [docs](docs/) directory for data preparation instructions.

## Experiments

Two experiments comparing gene ordering strategies:

| Experiment | Description | RMSE | Pearson | R² |
|------------|-------------|------|---------|-----|
| **Original** | Default gene ordering | 0.6171 | 0.8313 | 0.6910 |
| **Pathway-Sorted** | KEGG pathway ordering | 0.6170 | 0.8314 | 0.6911 |

**Finding**: No statistically significant difference (paired t-test p=0.097), indicating robust feature learning regardless of gene ordering.

## Hardware Requirements

| Configuration | GPUs | Memory | Training Time |
|---------------|------|--------|---------------|
| Recommended | 8× H100 80GB | 640 GB | ~17 min |
| Minimum (GPU) | 1× RTX 3090 | 24 GB | ~4 hours |
| Apple Silicon | M1/M2/M3 Pro | 32 GB | ~8 hours |
| CPU Only | - | 64 GB | ~24 hours |

## Citation

If you use DeepSense in your research, please cite:

```bibtex
@inproceedings{khalilli2025deepsense,
  title={DeepSense: A Hybrid Graph Neural Network Framework for Cancer Drug Response Prediction},
  author={Khalilli, Ali},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2025}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [GDSC Consortium](https://www.cancerrxgene.org/) for drug sensitivity data
- [Hyperstack](https://www.hyperstack.cloud/) for cloud computing infrastructure
- [PyTorch Geometric](https://pyg.org/) for graph neural network primitives

## Contact

**Ali Khalilli** - [research@khalilli.ai](mailto:research@khalilli.ai)

Project Link: [https://github.com/alikhalilli/deepsense](https://github.com/alikhalilli/deepsense)

---

<div align="center">

Made with deep learning

</div>

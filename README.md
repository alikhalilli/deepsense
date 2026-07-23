# DeepSense

A hybrid graph neural network for predicting cancer drug response (pIC₅₀) from molecular structure and multi-omics cell line data.

The drug side is a message passing network over the molecular graph, with edge-conditioned messages, GRU state updates over 4 steps, and an 8-head self-attention layer for global context. The cell line side is a 2D convolutional encoder over 16,501 genes across four omics modalities. The two 64-dimensional embeddings are concatenated and passed through an MLP head. The whole model is 281,121 parameters.

A paper describing the method is in preparation; it has not been published yet.

## Results

On the GDSC dataset, 338,993 drug and cell line pairs:

| Metric | Value |
|--------|-------|
| RMSE | 0.617 |
| MAE | 0.461 |
| Pearson r | 0.831 |
| Spearman ρ | 0.806 |
| R² | 0.691 |

Training takes about 17.5 minutes on 8 H100s, at roughly 10,300 samples/sec.

I also ran the same model with genes ordered by KEGG pathway instead of the default ordering, to see whether the convolution was picking up on gene adjacency:

| Ordering | RMSE | Pearson | R² |
|----------|------|---------|-----|
| Default | 0.6171 | 0.8313 | 0.6910 |
| KEGG pathway | 0.6170 | 0.8314 | 0.6911 |

No significant difference (paired t-test, p=0.097), so the model doesn't appear to depend on how the genes are arranged.

## Install

```bash
git clone https://github.com/alikhalilli/deepsense.git
cd deepsense
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Needs Python 3.10+, and CUDA 11.8+ or Apple Silicon for GPU support.

## Use

Training:

```bash
python scripts/train_research.py --config configs/train_config.yaml   # single GPU
python scripts/train_h200.py --config configs/train_config_h100.yaml  # 8 GPUs
sbatch configs/train_h200_single.sbatch                               # SLURM
```

Inference:

```python
from deepsense.models import DeepSense
from deepsense.config import DeepSenseConfig
import torch

config = DeepSenseConfig()
model = DeepSense(config)
model.load_state_dict(torch.load("experiments/model_original/checkpoints/best.pt"))
model.eval()

with torch.no_grad():
    pIC50 = model(
        x=atom_features,           # [num_atoms, 29]
        edge_index=edge_index,     # [2, num_bonds]
        edge_attr=bond_features,   # [num_bonds, 7]
        batch=batch,               # [num_atoms]
        cell_features=cell_data,   # [batch_size, 16501, 4]
    )
```

Model and training hyperparameters live in YAML files under `configs/`.

## Model

| Component | Input | Output | Parameters |
|-----------|-------|--------|------------|
| Edge network | bond (7D) | 29×29 matrix | 433K |
| MPNN, 4 steps | atom (29D) | atom (29D) | 5.1K |
| Transformer | atoms (29D) | 64D | 33K |
| Cell CNN | 16501×4 | 64D | 9.0K |
| MLP head | 128D | 1D | 66K |

Atoms are encoded in 29 dimensions (type, valence, hydrogen count, hybridization), bonds in 7 (type, conjugation, self-loop). Each cell line is 16,501 genes by 4 modalities: expression, mutation, methylation, and copy number.

## Data

GDSC (Genomics of Drug Sensitivity in Cancer): 338,993 samples, 406 drugs, 985 cell lines, 16,501 genes. Split 72.9 / 17.1 / 10.0 for train, validation, and test.

The dataset is too large to include here and has to be downloaded separately. See `docs/` for preparation steps.

## Hardware

| Setup | Memory | Training time |
|-------|--------|---------------|
| 8× H100 80GB | 640 GB | ~17 min |
| 1× RTX 3090 | 24 GB | ~4 hours |
| M1/M2/M3 Pro | 32 GB | ~8 hours |
| CPU only | 64 GB | ~24 hours |

## Layout

```
deepsense/     model, training loop, utilities
configs/       training configs and SLURM scripts
scripts/       train and inference entry points
paper/         paper draft and figures
docs/          research report and data preparation
experiments/   saved runs
```

## Acknowledgments

Drug sensitivity data from the [GDSC Consortium](https://www.cancerrxgene.org/). Compute from [Hyperstack](https://www.hyperstack.cloud/). Graph primitives from [PyTorch Geometric](https://pyg.org/).

## License

[MIT](LICENSE)

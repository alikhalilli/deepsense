# DeepSense paper (draft)

Unpublished draft, formatted with the ICML style file.

**Author:** Ali Khalilli
**Email:** research@khalilli.ai

## Paper Structure

```
paper/
├── icml2025_deepsense.tex    # Main paper
├── supplementary.tex          # Supplementary materials
├── references.bib             # BibTeX references
├── icml2024.sty              # ICML style file
├── Makefile                   # Build automation
├── README.md                  # This file
└── figures/
    ├── full_model.tex         # Complete architecture diagram
    ├── mpnn_architecture.tex  # Drug encoder detail
    ├── cell_encoder.tex       # Cell line encoder detail
    ├── data_pipeline.tex      # Data processing pipeline
    ├── training_curves.tex    # Training dynamics
    └── results_comparison.tex # Results bar chart
```

## Building the Paper

### Requirements

- LaTeX distribution (TeX Live 2023+ or MacTeX)
- Required packages: `tikz`, `pgfplots`, `amsmath`, `booktabs`, etc.

### Quick Build

```bash
# Build main paper
make paper

# Build all figures as standalone PDFs
make figures

# View PDF (macOS)
make view

# Clean auxiliary files
make clean
```

### Manual Build

```bash
pdflatex icml2025_deepsense
bibtex icml2025_deepsense
pdflatex icml2025_deepsense
pdflatex icml2025_deepsense
```

## Paper Contents

### Main Contributions

1. **DeepSense Architecture**: Hybrid GNN-CNN framework for drug response prediction
   - Edge-conditioned Message Passing Neural Network with GRU updates
   - Transformer encoder for global molecular context
   - Multi-omics CNN for cell line representation

2. **KEGG Pathway Investigation**: Systematic study of biologically-informed gene ordering

3. **Comprehensive Evaluation**: State-of-the-art results on GDSC benchmark
   - RMSE: 0.617
   - Pearson: 0.831
   - R²: 0.691

### Key Figures

| Figure | Description |
|--------|-------------|
| `full_model.tex` | Complete architecture overview with both branches |
| `mpnn_architecture.tex` | Detailed drug encoder with EdgeNetwork + GRU + Transformer |
| `cell_encoder.tex` | CNN architecture for multi-omics processing |
| `data_pipeline.tex` | Data preprocessing and KEGG pathway sorting |
| `training_curves.tex` | Training and validation RMSE over 40 epochs |
| `results_comparison.tex` | Bar chart comparing all metrics |

## Citation

```bibtex
@inproceedings{khalilli2025deepsense,
  title={DeepSense: A Hybrid Graph Neural Network Framework for Cancer Drug Response Prediction},
  author={Khalilli, Ali},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2025}
}
```

## Results Summary

| Metric | Original | Pathway-Sorted | Difference |
|--------|----------|----------------|------------|
| RMSE ↓ | 0.6171 | 0.6170 | -0.01% |
| MAE ↓ | 0.4611 | 0.4608 | -0.08% |
| Pearson ↑ | 0.8313 | 0.8314 | +0.01% |
| R² ↑ | 0.6910 | 0.6911 | +0.01% |

Statistical analysis shows no significant difference (paired t-test p=0.097).

## Training Environment

- **Hardware**: 8× NVIDIA H100 80GB (640GB total GPU memory)
- **Software**: PyTorch 2.5.1, PyTorch Geometric 2.7.0, CUDA 12.1
- **Training**: 40 epochs with early stopping (patience=15)

## Contact

For questions or collaboration:
- Email: research@khalilli.ai

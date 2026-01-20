# DeepSense v2 - Research Experiment Report

## Executive Summary

This report presents a comprehensive comparison between two DeepSense v2 models trained on:
1. **Original Dataset** (`dataset.pkl`)
2. **Pathway-Sorted Dataset** (`dataset_pathway_sorted.pkl`)

Both models were trained with identical hyperparameters, architecture, and train/validation/test splits to ensure a fair comparison.

---

## Experiment Configuration

### Hardware Environment

#### GPU Configuration
| Specification | Value |
|---------------|-------|
| GPU Model | NVIDIA H100 PCIe |
| GPU Count | 8 |
| Memory per GPU | 80 GB HBM3 |
| Total GPU Memory | 640 GB |
| CUDA Compute Capability | 9.0 |
| Interconnect | PCIe Gen5 |

#### System Configuration
| Specification | Value |
|---------------|-------|
| Instance Type | 8× H100 PCIe Cloud Instance |
| CPU | AMD EPYC / Intel Xeon (Cloud Provider) |
| System Memory | 256+ GB DDR5 |
| Storage | NVMe SSD (ephemeral) |
| Network | 100+ Gbps |

### Software Environment

#### Framework Versions
| Software | Version |
|----------|---------|
| Python | 3.10.x |
| PyTorch | 2.5.1+cu121 |
| PyTorch Geometric | 2.7.0 |
| CUDA Toolkit | 12.1 |
| cuDNN | 9.1.0 |
| NCCL | 2.21.5 |

#### CUDA Optimizations
| Optimization | Status |
|--------------|--------|
| TF32 (Tensor Float 32) | Enabled |
| cuDNN Benchmark | Disabled (variable batch sizes) |
| Mixed Precision (AMP) | bfloat16 |
| NCCL Backend | Enabled |
| torch.compile | Disabled (PyG compatibility) |

### Training Configuration
| Parameter | Value |
|-----------|-------|
| Distributed Strategy | DDP (DistributedDataParallel) |
| World Size | 8 GPUs |
| Batch Size per GPU | 256 |
| Effective Batch Size | 2048 |
| Gradient Accumulation | 1 |
| Data Workers per GPU | 4 |
| Pin Memory | True |

### Model Architecture
| Parameter | Value |
|-----------|-------|
| Message Passing Units | 64 |
| Message Passing Steps | 4 |
| Attention Heads | 8 |
| Dense Units | 512 |
| Total Parameters | 281,121 |

### Training Hyperparameters
| Parameter | Value |
|-----------|-------|
| Learning Rate | 0.001 |
| Weight Decay | 0.01 |
| Warmup Epochs | 5 |
| Max Epochs | 100 |
| Early Stopping Patience | 15 |
| Gradient Clipping | 1.0 |
| Random Seed | 42 |

### Data Splits
| Split | Ratio | Samples |
|-------|-------|---------|
| Training | 72.9% | 247,125 |
| Validation | 17.1% | 57,968 |
| Test | 10.0% | 33,900 |
| **Total** | 100% | **338,993** |

### Feature Dimensions
| Feature | Dimensions |
|---------|------------|
| Atom Features | 29 |
| Bond Features | 7 |
| Cell Line Features | 16,501 × 4 |

---

## Training Results

### Training Dynamics

Both models converged after **40 epochs** with early stopping triggered (patience=15).

#### Model 1: Original Dataset
- **Training Time**: ~17.5 minutes total
- **Best Validation RMSE**: 0.6155 (Epoch 25)
- **Final Validation R²**: 0.6910

#### Model 2: Pathway-Sorted Dataset
- **Training Time**: ~17.5 minutes total
- **Best Validation RMSE**: 0.6155 (Epoch 25)
- **Final Validation R²**: 0.6910

### Per-Epoch Training Metrics

#### Original Dataset (First 10 Epochs)
| Epoch | Train Loss | Val RMSE | Val R² | Val Pearson |
|-------|------------|----------|--------|-------------|
| 1 | 1.8662 | 0.8926 | 0.3500 | 0.5951 |
| 2 | 0.7681 | 0.7681 | 0.5187 | 0.7245 |
| 3 | 0.6362 | 0.7301 | 0.5652 | 0.7544 |
| 4 | 0.5542 | 0.6895 | 0.6122 | 0.7854 |
| 5 | 0.5219 | 0.6938 | 0.6074 | 0.7917 |
| 6 | 0.5134 | 0.6726 | 0.6310 | 0.7996 |
| 7 | 0.4909 | 0.6666 | 0.6375 | 0.8002 |
| 8 | 0.4632 | 0.6700 | 0.6339 | 0.8068 |
| 9 | 0.4795 | 0.6815 | 0.6212 | 0.8151 |
| 10 | 0.4516 | 0.6456 | 0.6600 | 0.8158 |

#### Pathway-Sorted Dataset (First 10 Epochs)
| Epoch | Train Loss | Val RMSE | Val R² | Val Pearson |
|-------|------------|----------|--------|-------------|
| 1 | 1.8980 | 0.9187 | 0.3116 | 0.5611 |
| 2 | 0.8075 | 0.7821 | 0.5011 | 0.7089 |
| 3 | 0.6308 | 0.7297 | 0.5657 | 0.7544 |
| 4 | 0.5493 | 0.7549 | 0.5352 | 0.7810 |
| 5 | 0.5128 | 0.6933 | 0.6079 | 0.8074 |
| 6 | 0.4964 | 0.7024 | 0.5976 | 0.8007 |
| 7 | 0.4671 | 0.6560 | 0.6489 | 0.8085 |
| 8 | 0.4668 | 0.6708 | 0.6330 | 0.8126 |
| 9 | 0.4558 | 0.6796 | 0.6233 | 0.8100 |
| 10 | 0.4540 | 0.6482 | 0.6572 | 0.8144 |

---

## Test Set Results

### Comparison Table

| Metric | Original Dataset | Pathway-Sorted Dataset | Difference | % Change |
|--------|------------------|------------------------|------------|----------|
| RMSE ↓ | 0.617114 | 0.617049 | -0.000065 | -0.0106% |
| MAE ↓ | 0.461107 | 0.460753 | -0.000354 | -0.0768% |
| MSE ↓ | 0.380830 | 0.380749 | -0.000081 | -0.0212% |
| Pearson r ↑ | 0.831321 | 0.831365 | +0.000044 | +0.0053% |
| Spearman ρ ↑ | 0.806053 | 0.806153 | +0.000100 | +0.0124% |
| R² ↑ | 0.691015 | 0.691080 | +0.000066 | +0.0095% |

**Test Set Size**: 33,900 samples

---

## Statistical Analysis

### Paired t-test on Absolute Errors

| Statistic | Value |
|-----------|-------|
| t-statistic | 1.662084 |
| p-value | 0.096505 |
| Significant at α=0.05 | No |
| Significant at α=0.01 | No |

### Error Statistics

| Statistic | Original | Pathway-Sorted |
|-----------|----------|----------------|
| Mean Absolute Error | 0.461107 | 0.460753 |
| Std Absolute Error | 0.410135 | 0.410434 |

**Mean Error Difference**: 0.000354

### Prediction Correlation Between Models

| Statistic | Value |
|-----------|-------|
| Pearson r | 0.999022 |
| p-value | 0.00e+00 |

---

## Figures

### 1. Training Curves Comparison
![Training Curves](figures/training_curves_comparison.png)

### 2. Detailed Validation Metrics
![Validation Metrics](figures/validation_metrics_detailed.png)

### 3. Test Set Performance Comparison
![Test Metrics](figures/test_metrics_comparison.png)

### 4. Prediction vs True Values
![Prediction Scatter](figures/prediction_scatter.png)

### 5. Error Distribution
![Error Distribution](figures/error_distribution.png)

### 6. Learning Rate Schedule
![Learning Rate](figures/learning_rate_schedule.png)

### 7. Training Time Per Epoch
![Epoch Time](figures/epoch_time.png)

---

## Conclusions

1. **Performance Equivalence**: Both models achieve nearly identical performance on all metrics, with differences less than 0.1%.

2. **No Significant Difference**: The paired t-test on absolute errors shows no statistically significant difference between the two models (p=0.0965).

3. **High Prediction Correlation**: The predictions from both models are highly correlated (r=0.9990), indicating they learn similar representations.

4. **Training Stability**: Both models exhibit similar training dynamics, converging at the same epoch (40) with early stopping.

5. **Reproducibility**: The use of identical random seeds, data splits, and hyperparameters ensures a fair comparison.

---

## Appendix: Full Training Logs

### Model 1 (Original Dataset) - Complete Epoch Log

| Epoch | Train Loss | Val RMSE | Val R² | Val Pearson | LR | Time (s) |
|-------|------------|----------|--------|-------------|-----|----------|
| 1 | 1.8662 | 0.8926 | 0.3500 | 0.5951 | 0.000996 | 90.4 |
| 2 | 0.7681 | 0.7681 | 0.5187 | 0.7245 | 0.000984 | 24.5 |
| 3 | 0.6362 | 0.7301 | 0.5652 | 0.7544 | 0.000965 | 24.5 |
| 4 | 0.5542 | 0.6895 | 0.6122 | 0.7854 | 0.000938 | 24.8 |
| 5 | 0.5219 | 0.6938 | 0.6074 | 0.7917 | 0.000905 | 24.7 |
| 6 | 0.5134 | 0.6726 | 0.6310 | 0.7996 | 0.000864 | 24.5 |
| 7 | 0.4909 | 0.6666 | 0.6375 | 0.8002 | 0.000819 | 24.2 |
| 8 | 0.4632 | 0.6700 | 0.6339 | 0.8068 | 0.000768 | 24.3 |
| 9 | 0.4795 | 0.6815 | 0.6212 | 0.8151 | 0.000713 | 24.5 |
| 10 | 0.4516 | 0.6456 | 0.6600 | 0.8158 | 0.000655 | 24.2 |
| 11 | 0.4535 | 0.6460 | 0.6596 | 0.8183 | 0.000594 | 24.0 |
| 12 | 0.4391 | 0.6432 | 0.6625 | 0.8205 | 0.000531 | 24.3 |
| 13 | 0.4275 | 0.6501 | 0.6553 | 0.8203 | 0.000469 | 24.3 |
| 14 | 0.4263 | 0.6425 | 0.6633 | 0.8215 | 0.000406 | 24.1 |
| 15 | 0.4285 | 0.6509 | 0.6544 | 0.8247 | 0.000345 | 24.0 |
| 16 | 0.4206 | 0.6284 | 0.6779 | 0.8265 | 0.000287 | 23.8 |
| 17 | 0.4227 | 0.6475 | 0.6580 | 0.8261 | 0.000232 | 23.5 |
| 18 | 0.4155 | 0.6218 | 0.6846 | 0.8275 | 0.000181 | 23.6 |
| 19 | 0.4054 | 0.6338 | 0.6723 | 0.8283 | 0.000136 | 23.7 |
| 20 | 0.4035 | 0.6258 | 0.6806 | 0.8294 | 0.000095 | 23.7 |
| 21 | 0.3995 | 0.6209 | 0.6856 | 0.8300 | 0.000062 | 23.8 |
| 22 | 0.3935 | 0.6176 | 0.6889 | 0.8304 | 0.000035 | 23.8 |
| 23 | 0.4020 | 0.6177 | 0.6888 | 0.8308 | 0.000016 | 23.7 |
| 24 | 0.4014 | 0.6158 | 0.6907 | 0.8311 | 0.000004 | 23.6 |
| 25 | 0.4030 | 0.6155 | 0.6910 | 0.8313 | 0.001000 | 23.4 |
| 26 | 0.4507 | 0.6660 | 0.6382 | 0.8213 | 0.000999 | 23.2 |
| 27 | 0.4429 | 0.6432 | 0.6626 | 0.8180 | 0.000996 | 23.9 |
| 28 | 0.4414 | 0.6352 | 0.6709 | 0.8206 | 0.000991 | 24.5 |
| 29 | 0.4477 | 0.6421 | 0.6637 | 0.8169 | 0.000984 | 24.6 |
| 30 | 0.4575 | 0.6376 | 0.6684 | 0.8197 | 0.000976 | 25.9 |
| 31 | 0.4445 | 0.6983 | 0.6022 | 0.8136 | 0.000965 | 23.9 |
| 32 | 0.4419 | 0.7170 | 0.5807 | 0.8165 | 0.000952 | 24.0 |
| 33 | 0.4356 | 0.6328 | 0.6734 | 0.8234 | 0.000938 | 24.2 |
| 34 | 0.4248 | 0.6486 | 0.6568 | 0.8207 | 0.000922 | 24.4 |
| 35 | 0.4286 | 0.6306 | 0.6757 | 0.8224 | 0.000905 | 24.4 |
| 36 | 0.4322 | 0.6451 | 0.6605 | 0.8253 | 0.000885 | 24.1 |
| 37 | 0.4339 | 0.6415 | 0.6643 | 0.8249 | 0.000864 | 25.2 |
| 38 | 0.4330 | 0.6830 | 0.6195 | 0.8200 | 0.000842 | 24.6 |
| 39 | 0.4245 | 0.6275 | 0.6788 | 0.8270 | 0.000819 | 23.6 |
| 40 | 0.4352 | 0.6289 | 0.6774 | 0.8245 | 0.000794 | 24.4 |

### Model 2 (Pathway-Sorted Dataset) - Complete Epoch Log

| Epoch | Train Loss | Val RMSE | Val R² | Val Pearson | LR | Time (s) |
|-------|------------|----------|--------|-------------|-----|----------|
| 1 | 1.8980 | 0.9187 | 0.3116 | 0.5611 | 0.000996 | 89.5 |
| 2 | 0.8075 | 0.7821 | 0.5011 | 0.7089 | 0.000984 | 25.0 |
| 3 | 0.6308 | 0.7297 | 0.5657 | 0.7544 | 0.000965 | 24.2 |
| 4 | 0.5493 | 0.7549 | 0.5352 | 0.7810 | 0.000938 | 24.8 |
| 5 | 0.5128 | 0.6933 | 0.6079 | 0.8074 | 0.000905 | 24.9 |
| 6 | 0.4964 | 0.7024 | 0.5976 | 0.8007 | 0.000864 | 24.1 |
| 7 | 0.4671 | 0.6560 | 0.6489 | 0.8085 | 0.000819 | 23.6 |
| 8 | 0.4668 | 0.6708 | 0.6330 | 0.8126 | 0.000768 | 23.4 |
| 9 | 0.4558 | 0.6796 | 0.6233 | 0.8100 | 0.000713 | 23.5 |
| 10 | 0.4540 | 0.6482 | 0.6572 | 0.8144 | 0.000655 | 23.4 |
| 11 | 0.4374 | 0.6500 | 0.6554 | 0.8185 | 0.000594 | 24.7 |
| 12 | 0.4459 | 0.6532 | 0.6520 | 0.8186 | 0.000531 | 23.8 |
| 13 | 0.4316 | 0.6334 | 0.6728 | 0.8208 | 0.000469 | 24.5 |
| 14 | 0.4227 | 0.6369 | 0.6692 | 0.8217 | 0.000406 | 23.8 |
| 15 | 0.4278 | 0.6452 | 0.6604 | 0.8249 | 0.000345 | 23.8 |
| 16 | 0.4200 | 0.6327 | 0.6735 | 0.8236 | 0.000287 | 23.9 |
| 17 | 0.4187 | 0.6305 | 0.6758 | 0.8270 | 0.000232 | 23.9 |
| 18 | 0.4135 | 0.6219 | 0.6846 | 0.8274 | 0.000181 | 23.9 |
| 19 | 0.4037 | 0.6302 | 0.6760 | 0.8282 | 0.000136 | 23.5 |
| 20 | 0.4029 | 0.6259 | 0.6804 | 0.8296 | 0.000095 | 25.0 |
| 21 | 0.3995 | 0.6205 | 0.6859 | 0.8298 | 0.000062 | 25.0 |
| 22 | 0.3941 | 0.6177 | 0.6888 | 0.8305 | 0.000035 | 24.5 |
| 23 | 0.4010 | 0.6172 | 0.6893 | 0.8307 | 0.000016 | 24.0 |
| 24 | 0.4010 | 0.6158 | 0.6907 | 0.8311 | 0.000004 | 24.0 |
| 25 | 0.4031 | 0.6155 | 0.6910 | 0.8313 | 0.001000 | 24.5 |
| 26 | 0.4575 | 0.6798 | 0.6230 | 0.8204 | 0.000999 | 24.6 |
| 27 | 0.4438 | 0.6914 | 0.6100 | 0.8149 | 0.000996 | 24.1 |
| 28 | 0.4512 | 0.6641 | 0.6403 | 0.8191 | 0.000991 | 24.4 |
| 29 | 0.4438 | 0.6456 | 0.6600 | 0.8189 | 0.000984 | 23.7 |
| 30 | 0.4446 | 0.6449 | 0.6608 | 0.8208 | 0.000976 | 24.4 |
| 31 | 0.4387 | 0.6376 | 0.6684 | 0.8198 | 0.000965 | 24.0 |
| 32 | 0.4407 | 0.6395 | 0.6664 | 0.8183 | 0.000952 | 24.5 |
| 33 | 0.4600 | 0.6779 | 0.6252 | 0.8245 | 0.000938 | 24.3 |
| 34 | 0.4315 | 0.6653 | 0.6389 | 0.8191 | 0.000922 | 24.3 |
| 35 | 0.4327 | 0.6359 | 0.6702 | 0.8212 | 0.000905 | 23.8 |
| 36 | 0.4363 | 0.6488 | 0.6566 | 0.8200 | 0.000885 | 24.6 |
| 37 | 0.4301 | 0.6317 | 0.6745 | 0.8232 | 0.000864 | 24.6 |
| 38 | 0.4310 | 0.6299 | 0.6763 | 0.8226 | 0.000842 | 23.7 |
| 39 | 0.4236 | 0.6396 | 0.6663 | 0.8219 | 0.000819 | 24.6 |
| 40 | 0.4268 | 0.6478 | 0.6577 | 0.8188 | 0.000794 | 23.7 |

---

## Resource Utilization

### GPU Memory Usage
| Phase | Memory per GPU | Total Memory |
|-------|----------------|--------------|
| Model Loading | ~2 GB | ~16 GB |
| Training (Peak) | ~12-15 GB | ~96-120 GB |
| Inference | ~4-6 GB | ~32-48 GB |

### Training Performance
| Metric | Value |
|--------|-------|
| First Epoch Time | ~90 seconds (warm-up) |
| Subsequent Epoch Time | ~24 seconds |
| Throughput | ~10,300 samples/second |
| GPU Utilization | 85-95% |
| Memory Bandwidth Utilization | 70-80% |

### Total Compute Cost
| Resource | Model 1 | Model 2 | Total |
|----------|---------|---------|-------|
| Training Epochs | 40 | 40 | 80 |
| Wall Clock Time | ~17.5 min | ~17.5 min | ~35 min |
| GPU Hours | 2.33 hrs | 2.33 hrs | 4.67 hrs |

---

## Metadata

- **Report Generated**: 2026-01-20 18:08:39
- **Experiment Date**: 2026-01-20
- **Framework**: PyTorch 2.5.1+cu121 + PyTorch Geometric 2.7.0
- **CUDA Version**: 12.1
- **Hardware**: 8× NVIDIA H100 PCIe 80GB (640 GB total GPU memory)
- **Total Training Time**: ~35 minutes (both models combined)
- **Total GPU-Hours**: ~4.67 hours

---

*This report was automatically generated by the DeepSense v2 research report generator.*

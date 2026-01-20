#!/usr/bin/env python3
"""Generate comparison table and visualizations for research paper.

Compares two trained models on the same test set.
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any
from scipy.stats import pearsonr, spearmanr, ttest_rel
from sklearn.metrics import r2_score


def load_experiment_results(experiment_dir: Path) -> Dict[str, Any]:
    """Load all results from an experiment directory."""
    results = {}

    # Load test metrics
    test_metrics_file = experiment_dir / 'results' / 'test_metrics.json'
    with open(test_metrics_file) as f:
        results['test_metrics'] = json.load(f)

    # Load config
    config_file = experiment_dir / 'results' / 'config.json'
    with open(config_file) as f:
        results['config'] = json.load(f)

    # Load training metrics
    training_file = experiment_dir / 'results' / 'training_metrics.csv'
    results['training_history'] = pd.read_csv(training_file)

    # Load predictions
    predictions_file = experiment_dir / 'results' / 'test_predictions.npz'
    pred_data = np.load(predictions_file)
    results['predictions'] = pred_data['predictions']
    results['targets'] = pred_data['targets']

    return results


def generate_comparison_table(model1_results: Dict, model2_results: Dict) -> pd.DataFrame:
    """Generate comparison table for test set metrics."""
    metrics = ['rmse', 'mae', 'mse', 'pearson', 'spearman', 'r2']
    metric_names = ['RMSE', 'MAE', 'MSE', 'Pearson r', 'Spearman ρ', 'R²']

    data = {
        'Metric': metric_names,
        'Original Dataset': [model1_results['test_metrics'][m] for m in metrics],
        'Pathway-Sorted Dataset': [model2_results['test_metrics'][m] for m in metrics],
    }

    df = pd.DataFrame(data)
    df['Difference'] = df['Pathway-Sorted Dataset'] - df['Original Dataset']
    df['% Change'] = (df['Difference'] / df['Original Dataset']) * 100

    return df


def statistical_comparison(pred1: np.ndarray, pred2: np.ndarray, targets: np.ndarray):
    """Perform statistical tests comparing the two models' predictions."""
    # Paired t-test on absolute errors
    errors1 = np.abs(pred1 - targets)
    errors2 = np.abs(pred2 - targets)

    t_stat, p_value = ttest_rel(errors1, errors2)

    # Correlation between model predictions
    pred_corr = pearsonr(pred1, pred2)[0]

    return {
        't_statistic': t_stat,
        'p_value': p_value,
        'prediction_correlation': pred_corr,
        'mean_error_diff': np.mean(errors1) - np.mean(errors2),
    }


def generate_full_report(base_dir: Path, output_dir: Path):
    """Generate full comparison report."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load results
    model1_dir = base_dir / 'model_original'
    model2_dir = base_dir / 'model_sorted'

    print("Loading Model 1 (Original) results...")
    model1_results = load_experiment_results(model1_dir)

    print("Loading Model 2 (Pathway-Sorted) results...")
    model2_results = load_experiment_results(model2_dir)

    # Verify same targets (same test set)
    assert np.allclose(model1_results['targets'], model2_results['targets']), \
        "Models were not evaluated on the same test set!"

    print(f"\nTest set size: {len(model1_results['targets'])} samples")

    # Generate comparison table
    comparison_df = generate_comparison_table(model1_results, model2_results)

    print("\n" + "=" * 80)
    print("  TEST SET COMPARISON TABLE")
    print("=" * 80)
    print(comparison_df.to_string(index=False, float_format='{:.6f}'.format))

    # Statistical comparison
    stats = statistical_comparison(
        model1_results['predictions'],
        model2_results['predictions'],
        model1_results['targets']
    )

    print("\n" + "=" * 80)
    print("  STATISTICAL ANALYSIS")
    print("=" * 80)
    print(f"  Paired t-test (absolute errors):")
    print(f"    t-statistic: {stats['t_statistic']:.4f}")
    print(f"    p-value: {stats['p_value']:.6f}")
    print(f"    Significant difference (α=0.05): {'Yes' if stats['p_value'] < 0.05 else 'No'}")
    print(f"\n  Prediction correlation between models: {stats['prediction_correlation']:.6f}")
    print(f"  Mean absolute error difference: {stats['mean_error_diff']:.6f}")

    # Training summary
    print("\n" + "=" * 80)
    print("  TRAINING SUMMARY")
    print("=" * 80)
    print(f"  Model 1 (Original): {len(model1_results['training_history'])} epochs")
    print(f"  Model 2 (Pathway-Sorted): {len(model2_results['training_history'])} epochs")
    print(f"\n  Best validation RMSE:")
    print(f"    Model 1: {model1_results['training_history']['val_rmse'].min():.6f}")
    print(f"    Model 2: {model2_results['training_history']['val_rmse'].min():.6f}")

    # Save outputs
    comparison_df.to_csv(output_dir / 'comparison_table.csv', index=False)

    with open(output_dir / 'statistical_analysis.json', 'w') as f:
        json.dump(stats, f, indent=2)

    # Combined summary
    summary = {
        'model1_name': 'Original Dataset',
        'model2_name': 'Pathway-Sorted Dataset',
        'test_samples': len(model1_results['targets']),
        'model1_test_metrics': model1_results['test_metrics'],
        'model2_test_metrics': model2_results['test_metrics'],
        'statistical_comparison': stats,
        'model1_epochs': len(model1_results['training_history']),
        'model2_epochs': len(model2_results['training_history']),
    }

    with open(output_dir / 'comparison_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n  Results saved to: {output_dir}")
    print("=" * 80)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Generate comparison report')
    parser.add_argument('--experiments_dir', type=str, required=True,
                        help='Directory containing experiment folders')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save comparison results')

    args = parser.parse_args()

    generate_full_report(Path(args.experiments_dir), Path(args.output_dir))

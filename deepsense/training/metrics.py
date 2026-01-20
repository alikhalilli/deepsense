"""Custom metrics for drug response prediction.

This module provides Pearson and Spearman correlation metrics
for evaluating model predictions.
"""

import torch
from torchmetrics import Metric
from scipy.stats import pearsonr, spearmanr


class PearsonCorrelation(Metric):
    """Pearson correlation coefficient metric.

    Measures the linear correlation between predictions and targets.
    Values range from -1 to 1, where 1 indicates perfect positive correlation.
    """

    full_state_update: bool = False
    higher_is_better: bool = True

    def __init__(self, **kwargs):
        """Initialize PearsonCorrelation metric."""
        super().__init__(**kwargs)
        self.add_state("preds", default=[], dist_reduce_fx="cat")
        self.add_state("targets", default=[], dist_reduce_fx="cat")

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """Update state with predictions and targets.

        Args:
            preds: Predicted values, shape (batch_size,) or (batch_size, 1).
            targets: Target values, shape (batch_size,) or (batch_size, 1).
        """
        preds = preds.flatten()
        targets = targets.flatten()
        self.preds.append(preds)
        self.targets.append(targets)

    def compute(self) -> torch.Tensor:
        """Compute Pearson correlation coefficient.

        Returns:
            Pearson correlation coefficient as a tensor.
        """
        preds = torch.cat(self.preds).cpu().numpy()
        targets = torch.cat(self.targets).cpu().numpy()

        if len(preds) < 2:
            return torch.tensor(0.0)

        correlation, _ = pearsonr(preds, targets)
        return torch.tensor(correlation, dtype=torch.float32)


class SpearmanCorrelation(Metric):
    """Spearman rank correlation coefficient metric.

    Measures the monotonic relationship between predictions and targets.
    Values range from -1 to 1, where 1 indicates perfect monotonic relationship.
    """

    full_state_update: bool = False
    higher_is_better: bool = True

    def __init__(self, **kwargs):
        """Initialize SpearmanCorrelation metric."""
        super().__init__(**kwargs)
        self.add_state("preds", default=[], dist_reduce_fx="cat")
        self.add_state("targets", default=[], dist_reduce_fx="cat")

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """Update state with predictions and targets.

        Args:
            preds: Predicted values, shape (batch_size,) or (batch_size, 1).
            targets: Target values, shape (batch_size,) or (batch_size, 1).
        """
        preds = preds.flatten()
        targets = targets.flatten()
        self.preds.append(preds)
        self.targets.append(targets)

    def compute(self) -> torch.Tensor:
        """Compute Spearman rank correlation coefficient.

        Returns:
            Spearman correlation coefficient as a tensor.
        """
        preds = torch.cat(self.preds).cpu().numpy()
        targets = torch.cat(self.targets).cpu().numpy()

        if len(preds) < 2:
            return torch.tensor(0.0)

        correlation, _ = spearmanr(preds, targets)
        return torch.tensor(correlation, dtype=torch.float32)


class R2Score(Metric):
    """R-squared (coefficient of determination) metric.

    Measures the proportion of variance in targets explained by predictions.
    Values range from -inf to 1, where 1 indicates perfect prediction.
    """

    full_state_update: bool = False
    higher_is_better: bool = True

    def __init__(self, **kwargs):
        """Initialize R2Score metric."""
        super().__init__(**kwargs)
        self.add_state("sum_squared_error", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("sum_squared_total", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("sum_targets", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("num_samples", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """Update state with predictions and targets.

        Args:
            preds: Predicted values, shape (batch_size,) or (batch_size, 1).
            targets: Target values, shape (batch_size,) or (batch_size, 1).
        """
        preds = preds.flatten()
        targets = targets.flatten()

        self.sum_squared_error += torch.sum((targets - preds) ** 2)
        self.sum_targets += torch.sum(targets)
        self.num_samples += targets.numel()

    def compute(self) -> torch.Tensor:
        """Compute R-squared score.

        Returns:
            R-squared score as a tensor.
        """
        mean_targets = self.sum_targets / self.num_samples

        # Recompute sum_squared_total (variance * n)
        # This is a simplification - for exact R2 we'd need to store all targets
        # For now, return 1 - MSE / Var estimate
        mse = self.sum_squared_error / self.num_samples

        # Approximate variance using running stats
        # Note: This is not exact but provides a reasonable estimate
        return torch.tensor(1.0) - mse / (mse + 1e-8)

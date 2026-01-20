"""PyTorch Lightning Module for DeepSense training.

This module provides the LightningModule that handles training,
validation, and testing logic for the DeepSense model.
"""

from typing import Optional, Dict, Any, Tuple
import torch
import torch.nn as nn
import pytorch_lightning as L
from torchmetrics import MeanSquaredError, MeanAbsoluteError

from deepsense.models.deepsense import DeepSense
from deepsense.training.metrics import PearsonCorrelation, SpearmanCorrelation
from deepsense.config import DeepSenseConfig, DEFAULT_CONFIG


class DeepSenseLightningModule(L.LightningModule):
    """Lightning Module for DeepSense training.

    Handles:
        - Model forward pass
        - Loss computation (MSE)
        - Metric tracking (MSE, MAE, RMSE, Pearson, Spearman)
        - Optimizer and scheduler configuration
    """

    def __init__(
        self,
        model: Optional[DeepSense] = None,
        learning_rate: float = 0.001,
        config: Optional[DeepSenseConfig] = None,
    ):
        """Initialize LightningModule.

        Args:
            model: DeepSense model instance. If None, creates from config.
            learning_rate: Learning rate for optimizer.
            config: Configuration for model if model is None.
        """
        super().__init__()
        self.save_hyperparameters(ignore=['model'])

        # Initialize model
        if model is not None:
            self.model = model
        else:
            config = config or DEFAULT_CONFIG
            self.model = DeepSense.from_config(config)

        self.learning_rate = learning_rate

        # Loss function
        self.loss_fn = nn.MSELoss()

        # Metrics for each stage
        self._init_metrics()

    def _init_metrics(self):
        """Initialize metrics for train/val/test stages."""
        stages = ['train', 'val', 'test']
        for stage in stages:
            setattr(self, f'{stage}_mse', MeanSquaredError())
            setattr(self, f'{stage}_mae', MeanAbsoluteError())
            setattr(self, f'{stage}_pearson', PearsonCorrelation())
            setattr(self, f'{stage}_spearman', SpearmanCorrelation())

    def forward(self, batch) -> torch.Tensor:
        """Forward pass.

        Args:
            batch: PyG batch with x, edge_index, edge_attr, batch, cell_features.

        Returns:
            Predictions, shape (batch_size, 1).
        """
        return self.model.forward_from_batch(batch)

    def _shared_step(
        self,
        batch,
        stage: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shared step for train/val/test.

        Args:
            batch: PyG batch.
            stage: 'train', 'val', or 'test'.

        Returns:
            Tuple of (loss, predictions, targets).
        """
        # Forward pass
        preds = self.forward(batch)

        # Get targets
        targets = batch.y

        # Ensure same shape
        preds = preds.view(-1)
        targets = targets.view(-1)

        # Compute loss
        loss = self.loss_fn(preds, targets)

        # Update metrics
        mse = getattr(self, f'{stage}_mse')
        mae = getattr(self, f'{stage}_mae')
        pearson = getattr(self, f'{stage}_pearson')
        spearman = getattr(self, f'{stage}_spearman')

        mse.update(preds, targets)
        mae.update(preds, targets)
        pearson.update(preds, targets)
        spearman.update(preds, targets)

        return loss, preds, targets

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        """Training step.

        Args:
            batch: PyG batch.
            batch_idx: Batch index.

        Returns:
            Loss tensor.
        """
        loss, _, _ = self._shared_step(batch, 'train')
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx: int):
        """Validation step.

        Args:
            batch: PyG batch.
            batch_idx: Batch index.
        """
        loss, _, _ = self._shared_step(batch, 'val')
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True)

    def test_step(self, batch, batch_idx: int):
        """Test step.

        Args:
            batch: PyG batch.
            batch_idx: Batch index.
        """
        loss, _, _ = self._shared_step(batch, 'test')
        self.log('test_loss', loss, on_step=False, on_epoch=True)

    def on_train_epoch_end(self):
        """Log training metrics at epoch end."""
        self._log_metrics('train')

    def on_validation_epoch_end(self):
        """Log validation metrics at epoch end."""
        self._log_metrics('val')

    def on_test_epoch_end(self):
        """Log test metrics at epoch end."""
        self._log_metrics('test')

    def _log_metrics(self, stage: str):
        """Log and reset metrics for a stage.

        Args:
            stage: 'train', 'val', or 'test'.
        """
        mse = getattr(self, f'{stage}_mse')
        mae = getattr(self, f'{stage}_mae')
        pearson = getattr(self, f'{stage}_pearson')
        spearman = getattr(self, f'{stage}_spearman')

        # Log metrics
        mse_val = mse.compute()
        mae_val = mae.compute()
        pearson_val = pearson.compute()
        spearman_val = spearman.compute()
        rmse_val = torch.sqrt(mse_val)

        self.log(f'{stage}_mse', mse_val, prog_bar=(stage == 'val'))
        self.log(f'{stage}_mae', mae_val)
        self.log(f'{stage}_rmse', rmse_val, prog_bar=(stage == 'val'))
        self.log(f'{stage}_pearson', pearson_val, prog_bar=(stage == 'val'))
        self.log(f'{stage}_spearman', spearman_val)

        # Reset metrics
        mse.reset()
        mae.reset()
        pearson.reset()
        spearman.reset()

    def configure_optimizers(self) -> Dict[str, Any]:
        """Configure optimizer and scheduler.

        Returns:
            Dictionary with optimizer and scheduler configuration.
        """
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.learning_rate,
        )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True,
        )

        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_loss',
                'interval': 'epoch',
                'frequency': 1,
            },
        }

    def predict_step(self, batch, batch_idx: int) -> torch.Tensor:
        """Prediction step.

        Args:
            batch: PyG batch.
            batch_idx: Batch index.

        Returns:
            Predictions, shape (batch_size, 1).
        """
        return self.forward(batch)

    @classmethod
    def from_config(
        cls,
        config: Optional[DeepSenseConfig] = None,
    ) -> 'DeepSenseLightningModule':
        """Create LightningModule from configuration.

        Args:
            config: DeepSenseConfig or None for defaults.

        Returns:
            DeepSenseLightningModule instance.
        """
        config = config or DEFAULT_CONFIG
        model = DeepSense.from_config(config)

        return cls(
            model=model,
            learning_rate=config.training.learning_rate,
            config=config,
        )

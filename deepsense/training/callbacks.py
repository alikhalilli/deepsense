"""Custom callbacks for DeepSense training.

This module provides callbacks for MPS memory management
and other training utilities.
"""

import torch
import pytorch_lightning as L
from pytorch_lightning.callbacks import Callback

from deepsense.utils.device import clear_memory, is_mps_available


class MPSMemoryCallback(Callback):
    """Callback for managing MPS (Apple Silicon) memory.

    Periodically clears the MPS cache to prevent memory buildup
    during training.
    """

    def __init__(self, clear_every_n_steps: int = 100):
        """Initialize callback.

        Args:
            clear_every_n_steps: Clear memory every N training steps.
        """
        super().__init__()
        self.clear_every_n_steps = clear_every_n_steps
        self._step_count = 0

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs,
        batch,
        batch_idx: int,
    ):
        """Called at the end of each training batch."""
        self._step_count += 1

        if self._step_count % self.clear_every_n_steps == 0:
            clear_memory()

    def on_validation_epoch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
    ):
        """Called at the end of validation epoch."""
        clear_memory()

    def on_train_epoch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
    ):
        """Called at the end of training epoch."""
        clear_memory()


class MetricsPrinterCallback(Callback):
    """Callback to print metrics summary at epoch end."""

    def __init__(self, print_train: bool = True, print_val: bool = True):
        """Initialize callback.

        Args:
            print_train: Whether to print training metrics.
            print_val: Whether to print validation metrics.
        """
        super().__init__()
        self.print_train = print_train
        self.print_val = print_val

    def on_train_epoch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
    ):
        """Print training metrics at epoch end."""
        if not self.print_train:
            return

        metrics = trainer.callback_metrics
        epoch = trainer.current_epoch

        train_loss = metrics.get('train_loss_epoch', metrics.get('train_loss', 'N/A'))
        if isinstance(train_loss, torch.Tensor):
            train_loss = f"{train_loss.item():.4f}"

        print(f"\n[Epoch {epoch}] Training - Loss: {train_loss}")

    def on_validation_epoch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
    ):
        """Print validation metrics at epoch end."""
        if not self.print_val:
            return

        metrics = trainer.callback_metrics
        epoch = trainer.current_epoch

        val_loss = metrics.get('val_loss', 'N/A')
        val_rmse = metrics.get('val_rmse', 'N/A')
        val_pearson = metrics.get('val_pearson', 'N/A')

        if isinstance(val_loss, torch.Tensor):
            val_loss = f"{val_loss.item():.4f}"
        if isinstance(val_rmse, torch.Tensor):
            val_rmse = f"{val_rmse.item():.4f}"
        if isinstance(val_pearson, torch.Tensor):
            val_pearson = f"{val_pearson.item():.4f}"

        print(f"[Epoch {epoch}] Validation - Loss: {val_loss}, RMSE: {val_rmse}, Pearson: {val_pearson}")

    def on_test_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
    ):
        """Print test metrics."""
        metrics = trainer.callback_metrics

        print("\n" + "=" * 50)
        print("TEST RESULTS")
        print("=" * 50)

        for key in ['test_loss', 'test_mse', 'test_mae', 'test_rmse', 'test_pearson', 'test_spearman']:
            value = metrics.get(key, 'N/A')
            if isinstance(value, torch.Tensor):
                value = f"{value.item():.4f}"
            print(f"  {key}: {value}")

        print("=" * 50)

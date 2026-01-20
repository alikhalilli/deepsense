#!/usr/bin/env python3
"""DeepSense v2 - Research-Grade Training Script.

Designed for rigorous experimental comparison with comprehensive logging
suitable for research papers.

Features:
- CSV logging of all metrics per epoch
- R² metric included
- Split indices saved/loaded for reproducible comparisons
- Test predictions saved for detailed analysis
- JSON config dump for full reproducibility
- TensorBoard logging for visualization

Usage:
    python scripts/train_research.py --config configs/experiment_original.yaml --experiment_name original_dataset
    python scripts/train_research.py --config configs/experiment_sorted.yaml --experiment_name sorted_dataset --split_indices_file /path/to/splits.npz
"""

import argparse
import csv
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Tuple, Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.cuda.amp import GradScaler, autocast
import yaml
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from torch_geometric.loader import DataLoader as PyGDataLoader

from deepsense.data.dataset import load_dataset_from_pickle, DrugResponseDataset
from deepsense.models.deepsense import DeepSense
from deepsense.config import DeepSenseConfig


@dataclass
class TrainingArgs:
    """Training arguments."""
    # Data
    data_path: str = ""
    experiment_name: str = "experiment"
    split_indices_file: str = ""  # Path to load/save split indices

    # Model
    message_units: int = 64
    message_steps: int = 4
    num_attention_heads: int = 8
    dense_units: int = 512

    # Training
    batch_size: int = 256
    epochs: int = 100
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    warmup_epochs: int = 5

    # Optimization
    use_amp: bool = True
    amp_dtype: str = "bfloat16"
    compile_model: bool = False
    gradient_checkpointing: bool = False
    gradient_clip: float = 1.0
    accumulation_steps: int = 1

    # Distributed
    num_workers: int = 4
    pin_memory: bool = True

    # Logging
    log_every: int = 100
    eval_every: int = 1
    save_every: int = 5

    # Paths
    output_dir: str = "experiments"

    # Misc
    seed: int = 42
    early_stopping_patience: int = 15

    # Split ratios
    train_ratio: float = 0.729
    val_ratio: float = 0.171


def load_config(config_path: str) -> TrainingArgs:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)

    args = TrainingArgs()
    for key, value in config_dict.items():
        if hasattr(args, key):
            setattr(args, key, value)

    return args


def setup_for_distributed(rank: int, world_size: int):
    """Initialize the distributed environment."""
    os.environ['MASTER_ADDR'] = os.environ.get('MASTER_ADDR', 'localhost')
    os.environ['MASTER_PORT'] = os.environ.get('MASTER_PORT', '12355')

    dist.init_process_group(
        backend='nccl',
        rank=rank,
        world_size=world_size,
    )
    torch.cuda.set_device(rank)


def cleanup_distributed():
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def setup_experiment_dirs(args: TrainingArgs) -> Dict[str, Path]:
    """Create experiment directory structure."""
    base_dir = Path(args.output_dir) / args.experiment_name

    dirs = {
        'root': base_dir,
        'checkpoints': base_dir / 'checkpoints',
        'logs': base_dir / 'logs',
        'tensorboard': base_dir / 'tensorboard',
        'results': base_dir / 'results',
    }

    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    return dirs


def setup_logging_for_rank(dirs: Dict[str, Path], rank: int, timestamp: str):
    """Setup logging - only rank 0 logs fully."""
    if rank == 0:
        log_file = dirs['logs'] / f"train_{timestamp}.log"

        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(log_file),
            ],
            force=True,
        )
    else:
        logging.basicConfig(level=logging.WARNING, force=True)


def setup_tensorboard(dirs: Dict[str, Path], rank: int, timestamp: str):
    """Setup TensorBoard writer."""
    if rank == 0:
        from torch.utils.tensorboard import SummaryWriter
        tb_dir = dirs['tensorboard'] / f"run_{timestamp}"
        tb_dir.mkdir(parents=True, exist_ok=True)
        return SummaryWriter(log_dir=str(tb_dir))
    return None


def setup_cuda_optimizations(rank: int):
    """Apply CUDA-specific optimizations."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False  # Important for PyG variable batches
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

    if rank == 0:
        logging.info("CUDA optimizations enabled: TF32, cudnn.benchmark=False")


class CSVLogger:
    """CSV logger for metrics."""

    def __init__(self, filepath: Path, fieldnames: list):
        self.filepath = filepath
        self.fieldnames = fieldnames

        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

    def log(self, metrics: dict):
        with open(self.filepath, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(metrics)


def save_split_indices(
    train_idx: list,
    val_idx: list,
    test_idx: list,
    filepath: Path
):
    """Save split indices to file."""
    np.savez(
        filepath,
        train=np.array(train_idx),
        val=np.array(val_idx),
        test=np.array(test_idx),
    )
    logging.info(f"Saved split indices to {filepath}")


def load_split_indices(filepath: Path) -> Tuple[list, list, list]:
    """Load split indices from file."""
    data = np.load(filepath)
    logging.info(f"Loaded split indices from {filepath}")
    return data['train'].tolist(), data['val'].tolist(), data['test'].tolist()


def create_splits_from_dataset(
    dataset: DrugResponseDataset,
    args: TrainingArgs,
    dirs: Dict[str, Path],
    rank: int,
) -> Tuple[list, list, list]:
    """Create or load train/val/test split indices."""

    # Check if we should load existing indices
    if args.split_indices_file and os.path.exists(args.split_indices_file):
        train_idx, val_idx, test_idx = load_split_indices(Path(args.split_indices_file))
        if rank == 0:
            logging.info(f"Using pre-existing splits from {args.split_indices_file}")
    else:
        # Create new splits
        from sklearn.model_selection import train_test_split

        n = len(dataset)
        indices = list(range(n))

        # First split: train+val vs test
        test_ratio = 1.0 - args.train_ratio - args.val_ratio
        train_val_idx, test_idx = train_test_split(
            indices,
            test_size=test_ratio,
            random_state=args.seed
        )

        # Second split: train vs val
        val_fraction = args.val_ratio / (args.train_ratio + args.val_ratio)
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=val_fraction,
            random_state=args.seed
        )

        # Save indices for reproducibility
        if rank == 0:
            split_file = dirs['results'] / 'split_indices.npz'
            save_split_indices(train_idx, val_idx, test_idx, split_file)

    return train_idx, val_idx, test_idx


def create_dataloaders_from_splits(
    dataset: DrugResponseDataset,
    train_idx: list,
    val_idx: list,
    test_idx: list,
    args: TrainingArgs,
    rank: int,
    world_size: int,
) -> Tuple[PyGDataLoader, PyGDataLoader, PyGDataLoader, Tuple[int, int, Tuple]]:
    """Create distributed data loaders from split indices."""

    # Get feature dimensions
    atom_dim, bond_dim, cell_shape = dataset.get_feature_dims()

    if rank == 0:
        logging.info(f"Dataset size: {len(dataset)}")
        logging.info(f"Feature dims: atom={atom_dim}, bond={bond_dim}, cell={cell_shape}")

    # Create subset datasets
    train_dataset = dataset.index_select(train_idx)
    val_dataset = dataset.index_select(val_idx)
    test_dataset = dataset.index_select(test_idx)

    if rank == 0:
        logging.info(f"Split: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")

    # Create distributed sampler for training
    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
    ) if world_size > 1 else None

    # Create data loaders
    train_loader = PyGDataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )

    val_loader = PyGDataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        persistent_workers=(args.num_workers > 0),
    )

    test_loader = PyGDataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        persistent_workers=(args.num_workers > 0),
    )

    return train_loader, val_loader, test_loader, (atom_dim, bond_dim, cell_shape)


def create_model(
    args: TrainingArgs,
    feature_dims: Tuple[int, int, Tuple],
    rank: int,
    world_size: int,
) -> Tuple[nn.Module, torch.device]:
    """Create and setup model."""
    atom_dim, bond_dim, cell_shape = feature_dims
    num_genes, num_omics = cell_shape

    config = DeepSenseConfig()
    config.mpnn.message_units = args.message_units
    config.mpnn.message_steps = args.message_steps
    config.transformer.num_attention_heads = args.num_attention_heads
    config.transformer.dense_dim = args.dense_units
    config.mlp.dense_units = args.dense_units
    config.cnn.num_genes = num_genes
    config.cnn.num_omics = num_omics

    model = DeepSense.from_config(config)

    if rank == 0:
        logging.info(f"Model parameters: {model.count_parameters():,}")

    device = torch.device(f"cuda:{rank}")
    model = model.to(device)

    if args.compile_model:
        if rank == 0:
            logging.info("Compiling model with torch.compile(dynamic=True)...")
        model = torch.compile(model, dynamic=True)

    if world_size > 1:
        model = DDP(model, device_ids=[rank], output_device=rank)
        if rank == 0:
            logging.info(f"Model wrapped with DDP (world_size={world_size})")

    return model, device


def train_epoch(
    model: nn.Module,
    train_loader: PyGDataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: GradScaler,
    device: torch.device,
    args: TrainingArgs,
    epoch: int,
    rank: int,
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0
    num_batches = len(train_loader)

    if hasattr(train_loader.sampler, 'set_epoch'):
        train_loader.sampler.set_epoch(epoch)

    amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16

    progress_bar = tqdm(
        train_loader,
        desc=f"Epoch {epoch+1}",
        disable=(rank != 0),
    )

    optimizer.zero_grad()

    for batch_idx, batch in enumerate(progress_bar):
        batch = batch.to(device)

        with autocast(dtype=amp_dtype, enabled=args.use_amp):
            if hasattr(model, 'module'):
                pred = model.module.forward_from_batch(batch)
            else:
                pred = model.forward_from_batch(batch)

            loss = criterion(pred.squeeze(), batch.y)
            loss = loss / args.accumulation_steps

        scaler.scale(loss).backward()

        if (batch_idx + 1) % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item() * args.accumulation_steps

        if rank == 0 and (batch_idx + 1) % args.log_every == 0:
            avg_loss = total_loss / (batch_idx + 1)
            progress_bar.set_postfix({'loss': f'{avg_loss:.4f}'})

    return total_loss / num_batches


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: PyGDataLoader,
    criterion: nn.Module,
    device: torch.device,
    args: TrainingArgs,
    return_predictions: bool = False,
) -> Dict[str, Any]:
    """Evaluate model with comprehensive metrics."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []

    amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16

    for batch in loader:
        batch = batch.to(device)

        with autocast(dtype=amp_dtype, enabled=args.use_amp):
            if hasattr(model, 'module'):
                pred = model.module.forward_from_batch(batch)
            else:
                pred = model.forward_from_batch(batch)

            loss = criterion(pred.squeeze(), batch.y)

        total_loss += loss.item()
        all_preds.extend(pred.squeeze().float().cpu().numpy())
        all_targets.extend(batch.y.cpu().numpy())

    # Compute metrics
    preds = np.array(all_preds)
    targets = np.array(all_targets)

    mse = np.mean((preds - targets) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(preds - targets))
    pearson_r = pearsonr(preds, targets)[0]
    spearman_r = spearmanr(preds, targets)[0]
    r2 = r2_score(targets, preds)

    result = {
        'loss': total_loss / len(loader),
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'pearson': pearson_r,
        'spearman': spearman_r,
        'r2': r2,
    }

    if return_predictions:
        result['predictions'] = preds
        result['targets'] = targets

    return result


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: GradScaler,
    epoch: int,
    metrics: Dict[str, float],
    args: TrainingArgs,
    dirs: Dict[str, Path],
    is_best: bool,
):
    """Save training checkpoint."""
    if hasattr(model, 'module'):
        model_state = model.module.state_dict()
    else:
        model_state = model.state_dict()

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model_state,
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'scaler_state_dict': scaler.state_dict(),
        'metrics': metrics,
        'args': asdict(args),
    }

    torch.save(checkpoint, dirs['checkpoints'] / 'latest.pt')

    if is_best:
        torch.save(checkpoint, dirs['checkpoints'] / 'best.pt')
        logging.info(f"Saved best model (val_rmse: {metrics['rmse']:.4f})")

    if (epoch + 1) % args.save_every == 0:
        torch.save(checkpoint, dirs['checkpoints'] / f'epoch_{epoch+1}.pt')


def save_test_results(
    metrics: Dict[str, Any],
    dirs: Dict[str, Path],
    args: TrainingArgs,
):
    """Save comprehensive test results."""
    results_dir = dirs['results']

    # Save predictions vs targets
    np.savez(
        results_dir / 'test_predictions.npz',
        predictions=metrics['predictions'],
        targets=metrics['targets'],
    )

    # Save summary metrics
    summary = {
        'experiment_name': args.experiment_name,
        'data_path': args.data_path,
        'rmse': float(metrics['rmse']),
        'mae': float(metrics['mae']),
        'mse': float(metrics['mse']),
        'pearson': float(metrics['pearson']),
        'spearman': float(metrics['spearman']),
        'r2': float(metrics['r2']),
        'test_samples': len(metrics['predictions']),
    }

    with open(results_dir / 'test_metrics.json', 'w') as f:
        json.dump(summary, f, indent=2)

    logging.info(f"Test results saved to {results_dir}")


def run_training(
    rank: int,
    world_size: int,
    dataset: DrugResponseDataset,
    args: TrainingArgs,
    split_indices: Tuple[list, list, list],
):
    """Main training function executed by each spawned process."""
    timestamp = time.strftime('%Y%m%d_%H%M%S')

    try:
        setup_for_distributed(rank, world_size)

        # Setup experiment directories (rank 0 only creates)
        dirs = setup_experiment_dirs(args)

        setup_logging_for_rank(dirs, rank, timestamp)

        if rank == 0:
            logging.info("=" * 70)
            logging.info(f"  DeepSense v2 - Research Training")
            logging.info(f"  Experiment: {args.experiment_name}")
            logging.info("=" * 70)
            logging.info(f"  World Size: {world_size}")
            logging.info(f"  Batch size per GPU: {args.batch_size}")
            logging.info(f"  Effective batch size: {args.batch_size * world_size}")
            logging.info(f"  Data path: {args.data_path}")

            # Save config
            with open(dirs['results'] / 'config.json', 'w') as f:
                json.dump(asdict(args), f, indent=2)
            logging.info(f"  Config saved to {dirs['results'] / 'config.json'}")

        setup_cuda_optimizations(rank)

        torch.manual_seed(args.seed + rank)
        np.random.seed(args.seed + rank)

        tb_writer = setup_tensorboard(dirs, rank, timestamp)

        # Setup CSV logger (rank 0 only)
        csv_logger = None
        if rank == 0:
            csv_logger = CSVLogger(
                dirs['results'] / 'training_metrics.csv',
                fieldnames=[
                    'epoch', 'train_loss', 'val_loss', 'val_mse', 'val_rmse',
                    'val_mae', 'val_pearson', 'val_spearman', 'val_r2', 'lr', 'epoch_time'
                ]
            )

        # Unpack split indices
        train_idx, val_idx, test_idx = split_indices

        # Create data loaders from pre-computed splits
        train_loader, val_loader, test_loader, feature_dims = create_dataloaders_from_splits(
            dataset, train_idx, val_idx, test_idx, args, rank, world_size
        )

        model, device = create_model(args, feature_dims, rank, world_size)

        optimizer = AdamW(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )

        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=max(1, args.epochs // 4),
            T_mult=2,
        )

        criterion = nn.MSELoss()
        scaler = GradScaler(enabled=args.use_amp)

        best_val_rmse = float('inf')
        patience_counter = 0

        if rank == 0:
            logging.info("\nStarting training...")

        for epoch in range(args.epochs):
            epoch_start = time.time()

            train_loss = train_epoch(
                model, train_loader, optimizer, criterion, scaler,
                device, args, epoch, rank
            )

            if (epoch + 1) % args.eval_every == 0:
                val_metrics = evaluate(model, val_loader, criterion, device, args)

                scheduler.step()

                epoch_time = time.time() - epoch_start
                current_lr = optimizer.param_groups[0]['lr']

                is_best = val_metrics['rmse'] < best_val_rmse
                if is_best:
                    best_val_rmse = val_metrics['rmse']
                    patience_counter = 0
                else:
                    patience_counter += 1

                if rank == 0:
                    logging.info(
                        f"Epoch {epoch+1}/{args.epochs} ({epoch_time:.1f}s) | "
                        f"Train Loss: {train_loss:.4f} | "
                        f"Val RMSE: {val_metrics['rmse']:.4f} | "
                        f"Val R²: {val_metrics['r2']:.4f} | "
                        f"Val Pearson: {val_metrics['pearson']:.4f}"
                        f"{' *' if is_best else ''}"
                    )

                    # CSV logging
                    csv_logger.log({
                        'epoch': epoch + 1,
                        'train_loss': train_loss,
                        'val_loss': val_metrics['loss'],
                        'val_mse': val_metrics['mse'],
                        'val_rmse': val_metrics['rmse'],
                        'val_mae': val_metrics['mae'],
                        'val_pearson': val_metrics['pearson'],
                        'val_spearman': val_metrics['spearman'],
                        'val_r2': val_metrics['r2'],
                        'lr': current_lr,
                        'epoch_time': epoch_time,
                    })

                    # TensorBoard logging
                    if tb_writer:
                        tb_writer.add_scalar('Loss/train', train_loss, epoch)
                        tb_writer.add_scalar('Loss/val', val_metrics['loss'], epoch)
                        tb_writer.add_scalar('Metrics/val_rmse', val_metrics['rmse'], epoch)
                        tb_writer.add_scalar('Metrics/val_mae', val_metrics['mae'], epoch)
                        tb_writer.add_scalar('Metrics/val_pearson', val_metrics['pearson'], epoch)
                        tb_writer.add_scalar('Metrics/val_spearman', val_metrics['spearman'], epoch)
                        tb_writer.add_scalar('Metrics/val_r2', val_metrics['r2'], epoch)
                        tb_writer.add_scalar('LR', current_lr, epoch)

                    save_checkpoint(
                        model, optimizer, scheduler, scaler,
                        epoch, val_metrics, args, dirs, is_best
                    )

                if patience_counter >= args.early_stopping_patience:
                    if rank == 0:
                        logging.info(f"Early stopping after {epoch+1} epochs")
                    break

        # Final test evaluation (rank 0 only)
        if rank == 0:
            logging.info("\n" + "=" * 70)
            logging.info("  Final Test Evaluation")
            logging.info("=" * 70)

            # Load best model
            best_checkpoint = torch.load(
                dirs['checkpoints'] / 'best.pt',
                map_location=device,
                weights_only=False,
            )
            if hasattr(model, 'module'):
                model.module.load_state_dict(best_checkpoint['model_state_dict'])
            else:
                model.load_state_dict(best_checkpoint['model_state_dict'])

            test_metrics = evaluate(
                model, test_loader, criterion, device, args,
                return_predictions=True
            )

            logging.info(f"  Test Samples: {len(test_metrics['predictions'])}")
            logging.info(f"  RMSE:         {test_metrics['rmse']:.4f}")
            logging.info(f"  MAE:          {test_metrics['mae']:.4f}")
            logging.info(f"  MSE:          {test_metrics['mse']:.4f}")
            logging.info(f"  Pearson:      {test_metrics['pearson']:.4f}")
            logging.info(f"  Spearman:     {test_metrics['spearman']:.4f}")
            logging.info(f"  R²:           {test_metrics['r2']:.4f}")

            # Save test results
            save_test_results(test_metrics, dirs, args)

            if tb_writer:
                tb_writer.add_scalar('Test/rmse', test_metrics['rmse'], 0)
                tb_writer.add_scalar('Test/mae', test_metrics['mae'], 0)
                tb_writer.add_scalar('Test/pearson', test_metrics['pearson'], 0)
                tb_writer.add_scalar('Test/spearman', test_metrics['spearman'], 0)
                tb_writer.add_scalar('Test/r2', test_metrics['r2'], 0)
                tb_writer.close()

            logging.info("\n" + "=" * 70)
            logging.info("  Training Complete!")
            logging.info(f"  Results saved to: {dirs['results']}")
            logging.info("=" * 70)

    finally:
        cleanup_distributed()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='DeepSense v2 - Research Training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--config', type=str, required=True, help='Config YAML file')
    parser.add_argument('--experiment_name', type=str, help='Experiment name')
    parser.add_argument('--data_path', type=str, help='Override data path')
    parser.add_argument('--split_indices_file', type=str, help='Path to split indices file')
    parser.add_argument('--epochs', type=int, help='Override epochs')
    parser.add_argument('--batch_size', type=int, help='Override batch size')
    cli_args = parser.parse_args()

    args = load_config(cli_args.config)

    # Override with CLI args
    if cli_args.experiment_name:
        args.experiment_name = cli_args.experiment_name
    if cli_args.data_path:
        args.data_path = cli_args.data_path
    if cli_args.split_indices_file:
        args.split_indices_file = cli_args.split_indices_file
    if cli_args.epochs:
        args.epochs = cli_args.epochs
    if cli_args.batch_size:
        args.batch_size = cli_args.batch_size

    world_size = torch.cuda.device_count()

    if world_size == 0:
        raise RuntimeError("No CUDA GPUs available!")

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
    )

    logging.info("=" * 70)
    logging.info("  DeepSense v2 - Research Training (Dataset Loading)")
    logging.info("=" * 70)
    logging.info(f"  Experiment: {args.experiment_name}")
    logging.info(f"  Available GPUs: {world_size}")
    logging.info(f"  Data path: {args.data_path}")
    logging.info("")
    logging.info("  Loading dataset...")

    dataset = load_dataset_from_pickle(args.data_path)

    logging.info(f"  Dataset loaded: {len(dataset)} samples")

    # Create or load split indices BEFORE spawning
    # This ensures all processes use the same indices
    dirs = setup_experiment_dirs(args)

    if args.split_indices_file and os.path.exists(args.split_indices_file):
        train_idx, val_idx, test_idx = load_split_indices(Path(args.split_indices_file))
        logging.info(f"  Loaded splits from: {args.split_indices_file}")
    else:
        from sklearn.model_selection import train_test_split

        n = len(dataset)
        indices = list(range(n))

        test_ratio = 1.0 - args.train_ratio - args.val_ratio
        train_val_idx, test_idx = train_test_split(
            indices,
            test_size=test_ratio,
            random_state=args.seed
        )

        val_fraction = args.val_ratio / (args.train_ratio + args.val_ratio)
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=val_fraction,
            random_state=args.seed
        )

        # Save for the other experiment
        split_file = dirs['results'] / 'split_indices.npz'
        save_split_indices(train_idx, val_idx, test_idx, split_file)

    logging.info(f"  Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
    logging.info(f"  Spawning {world_size} processes...")
    logging.info("=" * 70)

    split_indices = (train_idx, val_idx, test_idx)

    mp.spawn(
        run_training,
        args=(world_size, dataset, args, split_indices),
        nprocs=world_size,
        join=True,
    )


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()

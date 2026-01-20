#!/usr/bin/env python3
"""DeepSense v2 - H200 Optimized Training Script.

Uses torch.multiprocessing.spawn() following PyG best practices for distributed
training. Dataset is loaded ONCE before spawning processes, and shared via
torch.multiprocessing's automatic shared memory mechanism.

This approach avoids the N-copies-of-dataset problem that occurs with torchrun,
where each process independently loads the entire dataset.

Reference: https://pytorch-geometric.readthedocs.io/en/latest/tutorial/multi_gpu_vanilla.html

Optimizations:
- Distributed Data Parallel (DDP) for multi-GPU training
- Automatic Mixed Precision (AMP) with bfloat16 for H200
- torch.compile for graph optimization
- TF32 for Tensor Core acceleration
- Dataset shared across processes (single copy in memory)

Usage:
    # Multi-GPU (8 GPUs)
    python scripts/train_h200.py --config configs/train_config.yaml

    # Specific GPUs via CUDA_VISIBLE_DEVICES
    CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train_h200.py --config configs/train_config.yaml
"""

import argparse
import logging
import os
import sys
import time
from dataclasses import dataclass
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

    # Model
    message_units: int = 64
    message_steps: int = 4
    num_attention_heads: int = 8
    dense_units: int = 512

    # Training
    batch_size: int = 256  # Per GPU
    epochs: int = 100
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    warmup_epochs: int = 5

    # Optimization
    use_amp: bool = True
    amp_dtype: str = "bfloat16"  # bfloat16 for H200
    compile_model: bool = True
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
    output_dir: str = "checkpoints"
    log_dir: str = "logs"
    tensorboard_dir: str = "tensorboard"

    # Misc
    seed: int = 42
    early_stopping_patience: int = 15

    # WandB
    use_wandb: bool = False
    wandb_project: str = "deepsense-v2"
    wandb_run_name: str = ""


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


def setup_logging_for_rank(args: TrainingArgs, rank: int):
    """Setup logging - only rank 0 logs fully."""
    if rank == 0:
        log_file = Path(args.log_dir) / f"train_{time.strftime('%Y%m%d_%H%M%S')}.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)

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


def setup_tensorboard(args: TrainingArgs, rank: int):
    """Setup TensorBoard writer."""
    if rank == 0:
        from torch.utils.tensorboard import SummaryWriter
        tb_dir = Path(args.tensorboard_dir) / f"run_{time.strftime('%Y%m%d_%H%M%S')}"
        tb_dir.mkdir(parents=True, exist_ok=True)
        return SummaryWriter(log_dir=str(tb_dir))
    return None


def setup_wandb(args: TrainingArgs, rank: int):
    """Setup Weights & Biases logging."""
    if rank == 0 and args.use_wandb:
        import wandb
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or f"deepsense_{time.strftime('%Y%m%d_%H%M%S')}",
            config=vars(args),
        )
        return wandb
    return None


def setup_cuda_optimizations(rank: int):
    """Apply CUDA-specific optimizations for H200."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    # Memory allocation optimization
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

    if rank == 0:
        logging.info("CUDA optimizations enabled: TF32")


def create_dataloaders_from_dataset(
    dataset: DrugResponseDataset,
    args: TrainingArgs,
    rank: int,
    world_size: int,
) -> Tuple[PyGDataLoader, PyGDataLoader, PyGDataLoader, Tuple[int, int, Tuple]]:
    """Create distributed data loaders from pre-loaded dataset.

    The dataset is already loaded and shared across processes via
    torch.multiprocessing's shared memory mechanism.
    """
    # Get feature dimensions
    atom_dim, bond_dim, cell_shape = dataset.get_feature_dims()

    if rank == 0:
        logging.info(f"Dataset size: {len(dataset)}")
        logging.info(f"Feature dims: atom={atom_dim}, bond={bond_dim}, cell={cell_shape}")

    # Split dataset (deterministic with same seed across all ranks)
    train_dataset, val_dataset, test_dataset = dataset.get_splits(
        train_ratio=0.729,
        val_ratio=0.171,
        random_state=args.seed,
    )

    if rank == 0:
        logging.info(f"Split: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")

    # Create distributed sampler for training
    # Each rank will sample its portion of the training data
    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
    ) if world_size > 1 else None

    # Create data loaders
    # persistent_workers=True keeps workers alive between epochs (avoids re-init)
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

    # Create config
    config = DeepSenseConfig()
    config.mpnn.message_units = args.message_units
    config.mpnn.message_steps = args.message_steps
    config.transformer.num_attention_heads = args.num_attention_heads
    config.transformer.dense_dim = args.dense_units
    config.mlp.dense_units = args.dense_units
    config.cnn.num_genes = num_genes
    config.cnn.num_omics = num_omics

    # Create model
    model = DeepSense.from_config(config)

    if rank == 0:
        logging.info(f"Model parameters: {model.count_parameters():,}")

    # Move to GPU for this rank
    device = torch.device(f"cuda:{rank}")
    model = model.to(device)

    # Compile model (PyTorch 2.0+)
    # Use dynamic=True for PyG since mini-batches have variable sizes
    # (different number of nodes/edges per batch)
    if args.compile_model:
        if rank == 0:
            logging.info("Compiling model with torch.compile(dynamic=True)...")
        model = torch.compile(model, dynamic=True)

    # Wrap with DDP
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

    # Set epoch for distributed sampler (important for shuffling)
    if hasattr(train_loader.sampler, 'set_epoch'):
        train_loader.sampler.set_epoch(epoch)

    # AMP dtype
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16

    progress_bar = tqdm(
        train_loader,
        desc=f"Epoch {epoch+1}",
        disable=(rank != 0),
    )

    optimizer.zero_grad()

    for batch_idx, batch in enumerate(progress_bar):
        batch = batch.to(device)

        # Forward pass with AMP
        with autocast(dtype=amp_dtype, enabled=args.use_amp):
            if hasattr(model, 'module'):
                pred = model.module.forward_from_batch(batch)
            else:
                pred = model.forward_from_batch(batch)

            loss = criterion(pred.squeeze(), batch.y)
            loss = loss / args.accumulation_steps

        # Backward pass
        scaler.scale(loss).backward()

        # Gradient accumulation
        if (batch_idx + 1) % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item() * args.accumulation_steps

        # Update progress bar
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
) -> Dict[str, float]:
    """Evaluate model."""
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

    return {
        'loss': total_loss / len(loader),
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'pearson': pearson_r,
        'spearman': spearman_r,
    }


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: GradScaler,
    epoch: int,
    metrics: Dict[str, float],
    args: TrainingArgs,
    is_best: bool,
):
    """Save training checkpoint."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get state dict (handle DDP)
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
        'args': vars(args),
    }

    # Save latest
    torch.save(checkpoint, output_dir / 'latest.pt')

    # Save best
    if is_best:
        torch.save(checkpoint, output_dir / 'best.pt')
        logging.info(f"Saved best model (val_rmse: {metrics['rmse']:.4f})")

    # Save periodic
    if (epoch + 1) % args.save_every == 0:
        torch.save(checkpoint, output_dir / f'epoch_{epoch+1}.pt')


def run_training(
    rank: int,
    world_size: int,
    dataset: DrugResponseDataset,
    args: TrainingArgs,
):
    """
    Main training function executed by each spawned process.

    This follows PyG's recommended pattern for multi-GPU training:
    - Dataset is loaded ONCE before spawning (in __main__)
    - Dataset is passed here and shared via torch.multiprocessing
    - Each process initializes DDP and trains on its portion of data

    Args:
        rank: Process rank (0 to world_size-1), corresponds to GPU ID
        world_size: Total number of processes/GPUs
        dataset: Pre-loaded dataset (shared across processes)
        args: Training configuration
    """
    try:
        # Initialize distributed environment for this process
        setup_for_distributed(rank, world_size)

        # Setup logging (only rank 0 logs fully)
        setup_logging_for_rank(args, rank)

        if rank == 0:
            logging.info("=" * 70)
            logging.info("  DeepSense v2 - H200 Training (mp.spawn)")
            logging.info("=" * 70)
            logging.info(f"  World Size: {world_size}")
            logging.info(f"  Batch size per GPU: {args.batch_size}")
            logging.info(f"  Effective batch size: {args.batch_size * world_size}")
            logging.info(f"  Dataset loaded ONCE, shared across {world_size} processes")

        # Setup CUDA optimizations
        setup_cuda_optimizations(rank)

        # Set seed (different for each rank for data augmentation diversity)
        torch.manual_seed(args.seed + rank)
        np.random.seed(args.seed + rank)

        # Setup TensorBoard and WandB (only rank 0)
        tb_writer = setup_tensorboard(args, rank)
        wandb_run = setup_wandb(args, rank)

        # Create data loaders from the shared dataset
        train_loader, val_loader, test_loader, feature_dims = create_dataloaders_from_dataset(
            dataset, args, rank, world_size
        )

        # Create model
        model, device = create_model(args, feature_dims, rank, world_size)

        # Setup optimizer
        optimizer = AdamW(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )

        # Setup scheduler
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=max(1, args.epochs // 4),
            T_mult=2,
        )

        # Setup loss and scaler
        criterion = nn.MSELoss()
        scaler = GradScaler(enabled=args.use_amp)

        # Training loop
        best_val_rmse = float('inf')
        patience_counter = 0

        if rank == 0:
            logging.info("\nStarting training...")

        for epoch in range(args.epochs):
            epoch_start = time.time()

            # Train
            train_loss = train_epoch(
                model, train_loader, optimizer, criterion, scaler,
                device, args, epoch, rank
            )

            # Validate (all ranks compute, but only rank 0 logs/saves)
            if (epoch + 1) % args.eval_every == 0:
                val_metrics = evaluate(model, val_loader, criterion, device, args)

                # Update scheduler
                scheduler.step()

                epoch_time = time.time() - epoch_start

                # Check for improvement (all ranks track this for early stopping sync)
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
                        f"Val Pearson: {val_metrics['pearson']:.4f}"
                        f"{' *' if is_best else ''}"
                    )

                    # TensorBoard logging
                    if tb_writer:
                        tb_writer.add_scalar('Loss/train', train_loss, epoch)
                        tb_writer.add_scalar('Loss/val', val_metrics['loss'], epoch)
                        tb_writer.add_scalar('Metrics/val_rmse', val_metrics['rmse'], epoch)
                        tb_writer.add_scalar('Metrics/val_mae', val_metrics['mae'], epoch)
                        tb_writer.add_scalar('Metrics/val_pearson', val_metrics['pearson'], epoch)
                        tb_writer.add_scalar('Metrics/val_spearman', val_metrics['spearman'], epoch)
                        tb_writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)

                    # WandB logging
                    if wandb_run:
                        wandb_run.log({
                            'epoch': epoch,
                            'train_loss': train_loss,
                            'val_loss': val_metrics['loss'],
                            'val_rmse': val_metrics['rmse'],
                            'val_mae': val_metrics['mae'],
                            'val_pearson': val_metrics['pearson'],
                            'val_spearman': val_metrics['spearman'],
                            'lr': optimizer.param_groups[0]['lr'],
                        })

                    # Save checkpoint (only rank 0)
                    save_checkpoint(
                        model, optimizer, scheduler, scaler,
                        epoch, val_metrics, args, is_best
                    )

                # Early stopping (all ranks track patience_counter identically)
                if patience_counter >= args.early_stopping_patience:
                    if rank == 0:
                        logging.info(f"Early stopping after {epoch+1} epochs")
                    break

        # Final test evaluation (rank 0 only)
        if rank == 0:
            logging.info("\nFinal Test Evaluation:")

            # Load best model
            best_checkpoint = torch.load(
                Path(args.output_dir) / 'best.pt',
                map_location=device,
                weights_only=False,
            )
            if hasattr(model, 'module'):
                model.module.load_state_dict(best_checkpoint['model_state_dict'])
            else:
                model.load_state_dict(best_checkpoint['model_state_dict'])

            test_metrics = evaluate(model, test_loader, criterion, device, args)

            logging.info(f"  RMSE:     {test_metrics['rmse']:.4f}")
            logging.info(f"  MAE:      {test_metrics['mae']:.4f}")
            logging.info(f"  Pearson:  {test_metrics['pearson']:.4f}")
            logging.info(f"  Spearman: {test_metrics['spearman']:.4f}")

            if tb_writer:
                tb_writer.add_scalar('Test/rmse', test_metrics['rmse'], 0)
                tb_writer.add_scalar('Test/mae', test_metrics['mae'], 0)
                tb_writer.add_scalar('Test/pearson', test_metrics['pearson'], 0)
                tb_writer.add_scalar('Test/spearman', test_metrics['spearman'], 0)
                tb_writer.close()

            if wandb_run:
                wandb_run.log({
                    'test_rmse': test_metrics['rmse'],
                    'test_mae': test_metrics['mae'],
                    'test_pearson': test_metrics['pearson'],
                    'test_spearman': test_metrics['spearman'],
                })
                wandb_run.finish()

            logging.info("\n" + "=" * 70)
            logging.info("  Training Complete!")
            logging.info("=" * 70)

    finally:
        # Cleanup
        cleanup_distributed()


def main():
    """
    Main entry point.

    Following PyG's recommended pattern for multi-GPU training:
    1. Load dataset ONCE here (before spawning processes)
    2. Spawn processes via mp.spawn()
    3. Dataset is automatically shared via torch.multiprocessing

    This avoids the N-copies problem where torchrun would cause each
    process to independently load the entire dataset.
    """
    # Parse arguments
    parser = argparse.ArgumentParser(
        description='DeepSense v2 - H200 Training (mp.spawn)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
    python scripts/train_h200.py --config configs/train_config.yaml

    # Use specific GPUs
    CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train_h200.py --config configs/train_config.yaml
        """
    )
    parser.add_argument('--config', type=str, required=True, help='Config YAML file')
    parser.add_argument('--data_path', type=str, help='Override data path')
    parser.add_argument('--epochs', type=int, help='Override epochs')
    parser.add_argument('--batch_size', type=int, help='Override batch size')
    parser.add_argument('--learning_rate', type=float, help='Override learning rate')
    cli_args = parser.parse_args()

    # Load config
    args = load_config(cli_args.config)

    # Override with CLI args
    if cli_args.data_path:
        args.data_path = cli_args.data_path
    if cli_args.epochs:
        args.epochs = cli_args.epochs
    if cli_args.batch_size:
        args.batch_size = cli_args.batch_size
    if cli_args.learning_rate:
        args.learning_rate = cli_args.learning_rate

    # Determine world size from available GPUs
    world_size = torch.cuda.device_count()

    if world_size == 0:
        raise RuntimeError("No CUDA GPUs available!")

    # Setup basic logging for main process (before spawn)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
    )

    logging.info("=" * 70)
    logging.info("  DeepSense v2 - Dataset Loading (ONCE)")
    logging.info("=" * 70)
    logging.info(f"  Available GPUs: {world_size}")
    logging.info(f"  Data path: {args.data_path}")
    logging.info("")
    logging.info("  Loading dataset ONCE before spawning processes...")
    logging.info("  This will be shared across all GPUs via torch.multiprocessing")
    logging.info("")

    # =========================================================================
    # CRITICAL: Load dataset ONCE here, BEFORE spawning processes
    # This follows PyG's recommended pattern:
    # "Note that we initialize the dataset before spawning any processes.
    #  With this, we only initialize the dataset once, and any data inside
    #  it will be automatically moved to shared memory via torch.multiprocessing
    #  such that processes do not need to create their own replica of the data."
    # =========================================================================
    dataset = load_dataset_from_pickle(args.data_path)

    logging.info(f"  Dataset loaded: {len(dataset)} samples")
    logging.info(f"  Spawning {world_size} processes...")
    logging.info("=" * 70)

    # =========================================================================
    # Spawn processes - dataset is passed as argument
    # torch.multiprocessing will automatically move tensors to shared memory
    # =========================================================================
    mp.spawn(
        run_training,
        args=(world_size, dataset, args),
        nprocs=world_size,
        join=True,
    )


if __name__ == '__main__':
    # Required for CUDA + multiprocessing
    mp.set_start_method('spawn', force=True)
    main()

#!/usr/bin/env python3
"""DeepSense v2 - Inference Script.

Predict drug response (pIC50) for drug-cell line pairs.

Usage:
    # Single prediction
    python scripts/inference.py --checkpoint checkpoints/best.pt \
        --smiles "CC(=O)Oc1ccccc1C(=O)O" \
        --cell_features path/to/cell_features.npy

    # Batch prediction from CSV
    python scripts/inference.py --checkpoint checkpoints/best.pt \
        --input predictions_input.csv \
        --output predictions_output.csv

    # Interactive mode
    python scripts/inference.py --checkpoint checkpoints/best.pt --interactive
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
import pandas as pd
import torch

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from deepsense.models.deepsense import DeepSense
from deepsense.config import DeepSenseConfig
from deepsense.data.molecular_graph import smiles_to_graph
from deepsense.data.dataset import DrugCellData


def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
    )


def load_model(checkpoint_path: str, device: torch.device) -> DeepSense:
    """Load trained model from checkpoint.

    Args:
        checkpoint_path: Path to the checkpoint file.
        device: Device to load the model on.

    Returns:
        Loaded DeepSense model in eval mode.
    """
    logging.info(f"Loading model from {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Get config from checkpoint if available
    if 'args' in checkpoint:
        args = checkpoint['args']
        config = DeepSenseConfig()
        config.mpnn.message_units = args.get('message_units', 64)
        config.mpnn.message_steps = args.get('message_steps', 4)
        config.transformer.num_attention_heads = args.get('num_attention_heads', 8)
        config.transformer.dense_dim = args.get('dense_units', 512)
        config.mlp.dense_units = args.get('dense_units', 512)
    else:
        config = DeepSenseConfig()

    # Create model
    model = DeepSense.from_config(config)

    # Load state dict
    state_dict = checkpoint['model_state_dict']

    # Handle compiled model state dict (remove _orig_mod prefix if present)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('_orig_mod.'):
            new_state_dict[k[10:]] = v
        else:
            new_state_dict[k] = v

    model.load_state_dict(new_state_dict)
    model = model.to(device)
    model.eval()

    logging.info(f"Model loaded successfully ({model.count_parameters():,} parameters)")

    return model


def predict_single(
    model: DeepSense,
    smiles: str,
    cell_features: np.ndarray,
    device: torch.device,
) -> float:
    """Predict pIC50 for a single drug-cell line pair.

    Args:
        model: Trained DeepSense model.
        smiles: SMILES string for the drug.
        cell_features: Cell line features array, shape (num_genes, num_omics).
        device: Device to run inference on.

    Returns:
        Predicted pIC50 value.
    """
    # Convert to PyG Data
    data = smiles_to_graph(smiles, cell_features, target=0.0)

    if data is None:
        raise ValueError(f"Failed to parse SMILES: {smiles}")

    # Convert to DrugCellData for proper batching
    drug_cell_data = DrugCellData(
        x=data.x,
        edge_index=data.edge_index,
        edge_attr=data.edge_attr,
        cell_features=data.cell_features,
        y=data.y,
    )

    # Create batch (single sample)
    from torch_geometric.loader import DataLoader as PyGDataLoader
    loader = PyGDataLoader([drug_cell_data], batch_size=1)
    batch = next(iter(loader)).to(device)

    # Predict
    with torch.no_grad():
        pred = model.forward_from_batch(batch)

    return pred.item()


def predict_batch(
    model: DeepSense,
    smiles_list: List[str],
    cell_features_list: List[np.ndarray],
    device: torch.device,
    batch_size: int = 64,
) -> List[float]:
    """Predict pIC50 for multiple drug-cell line pairs.

    Args:
        model: Trained DeepSense model.
        smiles_list: List of SMILES strings.
        cell_features_list: List of cell line feature arrays.
        device: Device to run inference on.
        batch_size: Batch size for inference.

    Returns:
        List of predicted pIC50 values.
    """
    from torch_geometric.loader import DataLoader as PyGDataLoader

    # Convert to PyG Data objects
    data_list = []
    failed_indices = []

    for i, (smiles, cell_features) in enumerate(zip(smiles_list, cell_features_list)):
        data = smiles_to_graph(smiles, cell_features, target=0.0)

        if data is None:
            logging.warning(f"Failed to parse SMILES at index {i}: {smiles}")
            failed_indices.append(i)
            continue

        drug_cell_data = DrugCellData(
            x=data.x,
            edge_index=data.edge_index,
            edge_attr=data.edge_attr,
            cell_features=data.cell_features,
            y=data.y,
        )
        drug_cell_data.original_index = i
        data_list.append(drug_cell_data)

    # Create loader
    loader = PyGDataLoader(data_list, batch_size=batch_size, shuffle=False)

    # Predict
    predictions = [None] * len(smiles_list)

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            preds = model.forward_from_batch(batch)

            # Map predictions back to original indices
            for pred, idx in zip(preds.cpu().numpy(), batch.original_index.cpu().numpy()):
                predictions[idx] = float(pred)

    return predictions


def interactive_mode(model: DeepSense, device: torch.device):
    """Run interactive prediction mode."""
    print("\n" + "=" * 60)
    print("  DeepSense v2 - Interactive Inference")
    print("=" * 60)
    print("\nEnter 'quit' or 'exit' to stop.")
    print("You'll need to provide a SMILES string and cell line features.\n")

    while True:
        try:
            # Get SMILES
            smiles = input("SMILES: ").strip()
            if smiles.lower() in ['quit', 'exit', 'q']:
                break

            # Get cell features path
            cell_path = input("Cell features path (numpy .npy file): ").strip()
            if cell_path.lower() in ['quit', 'exit', 'q']:
                break

            # Load cell features
            if not os.path.exists(cell_path):
                print(f"Error: File not found: {cell_path}")
                continue

            cell_features = np.load(cell_path)

            # Predict
            pred = predict_single(model, smiles, cell_features, device)
            print(f"\n  Predicted pIC50: {pred:.4f}\n")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}\n")

    print("\nGoodbye!")


def main():
    parser = argparse.ArgumentParser(description='DeepSense v2 Inference')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--smiles', type=str,
                        help='SMILES string for single prediction')
    parser.add_argument('--cell_features', type=str,
                        help='Path to cell features numpy file for single prediction')
    parser.add_argument('--input', type=str,
                        help='Input CSV file for batch prediction')
    parser.add_argument('--output', type=str,
                        help='Output CSV file for batch prediction')
    parser.add_argument('--interactive', action='store_true',
                        help='Run in interactive mode')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device (auto, cuda, cpu)')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for batch prediction')

    args = parser.parse_args()

    setup_logging()

    # Setup device
    if args.device == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device(args.device)

    logging.info(f"Using device: {device}")

    # Load model
    model = load_model(args.checkpoint, device)

    # Run inference
    if args.interactive:
        interactive_mode(model, device)

    elif args.smiles and args.cell_features:
        # Single prediction
        cell_features = np.load(args.cell_features)
        pred = predict_single(model, args.smiles, cell_features, device)
        print(f"\nPredicted pIC50: {pred:.4f}")

    elif args.input:
        # Batch prediction
        if not args.output:
            args.output = args.input.replace('.csv', '_predictions.csv')

        logging.info(f"Reading input from {args.input}")
        df = pd.read_csv(args.input)

        # Expected columns: smiles, cell_features_path (or inline features)
        if 'smiles' not in df.columns:
            raise ValueError("Input CSV must have 'smiles' column")

        smiles_list = df['smiles'].tolist()

        # Load cell features
        if 'cell_features_path' in df.columns:
            cell_features_list = [np.load(p) for p in df['cell_features_path']]
        elif 'cell_features' in df.columns:
            # Assume inline numpy arrays (as string repr)
            cell_features_list = [np.array(eval(f)) for f in df['cell_features']]
        else:
            raise ValueError("Input CSV must have 'cell_features_path' or 'cell_features' column")

        # Predict
        logging.info(f"Running predictions on {len(smiles_list)} samples...")
        predictions = predict_batch(
            model, smiles_list, cell_features_list, device, args.batch_size
        )

        # Save output
        df['predicted_pIC50'] = predictions
        df.to_csv(args.output, index=False)
        logging.info(f"Predictions saved to {args.output}")

    else:
        parser.print_help()
        print("\nExamples:")
        print("  # Single prediction")
        print("  python scripts/inference.py --checkpoint checkpoints/best.pt \\")
        print("      --smiles 'CC(=O)Oc1ccccc1C(=O)O' --cell_features cell.npy")
        print("")
        print("  # Batch prediction")
        print("  python scripts/inference.py --checkpoint checkpoints/best.pt \\")
        print("      --input data.csv --output predictions.csv")
        print("")
        print("  # Interactive mode")
        print("  python scripts/inference.py --checkpoint checkpoints/best.pt --interactive")


if __name__ == '__main__':
    main()

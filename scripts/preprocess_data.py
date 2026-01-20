#!/usr/bin/env python3
"""Preprocess dataset to PyG format.

Run this ONCE before training to create the processed cache.
This avoids memory issues from multiple processes trying to process data simultaneously.

Usage:
    python scripts/preprocess_data.py --data_path /path/to/dataset.pkl
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from deepsense.data.dataset import load_dataset_from_pickle


def main():
    parser = argparse.ArgumentParser(description='Preprocess dataset to PyG format')
    parser.add_argument('--data_path', type=str, required=True, help='Path to raw pickle file')
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
    )

    logging.info("=" * 70)
    logging.info("  DeepSense v2 - Data Preprocessing")
    logging.info("=" * 70)
    logging.info(f"  Input: {args.data_path}")

    # Check if file exists
    if not os.path.exists(args.data_path):
        logging.error(f"File not found: {args.data_path}")
        sys.exit(1)

    # Load and process dataset (this will create the processed cache)
    logging.info("\nLoading and processing dataset...")
    logging.info("This may take several minutes for large datasets.")

    dataset = load_dataset_from_pickle(args.data_path)

    # Get info
    atom_dim, bond_dim, cell_shape = dataset.get_feature_dims()

    logging.info(f"\nDataset processed successfully!")
    logging.info(f"  Total samples: {len(dataset)}")
    logging.info(f"  Atom features: {atom_dim}")
    logging.info(f"  Bond features: {bond_dim}")
    logging.info(f"  Cell line shape: {cell_shape}")

    # Show cache location
    cache_dir = os.path.dirname(args.data_path)
    processed_dir = os.path.join(cache_dir, 'processed')
    logging.info(f"\nProcessed data cached at: {processed_dir}")
    logging.info("=" * 70)


if __name__ == '__main__':
    main()

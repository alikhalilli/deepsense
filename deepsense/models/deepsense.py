"""DeepSense: Drug Response Prediction Model.

This module implements the complete DeepSense model combining:
- DrugEncoder (MPNN + Transformer) for molecular graphs
- CellLineEncoder (CNN) for multi-omics cell line features
- MLP fusion head for predicting drug response (pIC50)
"""

import torch
import torch.nn as nn

from deepsense.models.drug_encoder import DrugEncoder
from deepsense.models.cell_encoder import CellLineEncoder
from deepsense.config import DeepSenseConfig, DEFAULT_CONFIG


class DeepSense(nn.Module):
    """DeepSense: Hybrid GNN-CNN model for drug response prediction.

    Architecture:
        Drug Branch:
            SMILES -> Graph -> MPNN (4 steps, GRU updates) -> Transformer -> (batch, 64)

        Cell Line Branch:
            Multi-omics (740, 4) -> Conv2D(32) -> Conv2D(64) -> BN -> GAP -> (batch, 64)

        Fusion:
            Concat (batch, 128) -> Dense(512) -> Dropout(0.2) -> Dense(128) -> Dense(1)

    Output: pIC50 prediction (continuous value)
    """

    def __init__(
        self,
        atom_dim: int = 29,
        bond_dim: int = 7,
        hidden_dim: int = 64,
        num_steps: int = 4,
        num_heads: int = 8,
        transformer_dense_dim: int = 512,
        num_genes: int = 740,
        num_omics: int = 4,
        mlp_dense_units: int = 512,
        mlp_hidden_units: int = 128,
        mlp_dropout: float = 0.2,
    ):
        """Initialize DeepSense model.

        Args:
            atom_dim: Dimension of atom features.
            bond_dim: Dimension of bond features.
            hidden_dim: Hidden dimension for MPNN and drug embedding.
            num_steps: Number of message passing steps.
            num_heads: Number of attention heads in Transformer.
            transformer_dense_dim: FFN hidden dimension in Transformer.
            num_genes: Number of genes in cell line features.
            num_omics: Number of omics types.
            mlp_dense_units: First dense layer units in MLP.
            mlp_hidden_units: Second dense layer units in MLP.
            mlp_dropout: Dropout rate in MLP.
        """
        super().__init__()

        # Drug encoder (MPNN + Transformer)
        self.drug_encoder = DrugEncoder(
            atom_dim=atom_dim,
            bond_dim=bond_dim,
            hidden_dim=hidden_dim,
            num_steps=num_steps,
            num_heads=num_heads,
            dense_dim=transformer_dense_dim,
        )

        # Cell line encoder (CNN)
        self.cell_encoder = CellLineEncoder(
            num_genes=num_genes,
            num_omics=num_omics,
        )

        # Calculate concatenated dimension
        concat_dim = self.drug_encoder.output_dim + self.cell_encoder.output_dim

        # MLP fusion head
        self.mlp = nn.Sequential(
            nn.Linear(concat_dim, mlp_dense_units),
            nn.ReLU(),
            nn.Dropout(mlp_dropout),
            nn.Linear(mlp_dense_units, mlp_hidden_units),
            nn.ReLU(),
            nn.Linear(mlp_hidden_units, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        cell_features: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass of DeepSense.

        Args:
            x: Atom features, shape (total_atoms, atom_dim).
            edge_index: Graph connectivity, shape (2, total_edges).
            edge_attr: Bond features, shape (total_edges, bond_dim).
            batch: Batch assignment for atoms, shape (total_atoms,).
            cell_features: Cell line features, shape (batch_size, num_genes, num_omics).

        Returns:
            Predicted pIC50 values, shape (batch_size, 1).
        """
        # Encode drug molecular graphs
        drug_embedding = self.drug_encoder(x, edge_index, edge_attr, batch)

        # Encode cell line features
        cell_embedding = self.cell_encoder(cell_features)

        # Concatenate embeddings
        combined = torch.cat([drug_embedding, cell_embedding], dim=-1)

        # Predict pIC50
        output = self.mlp(combined)

        return output

    def forward_from_batch(self, batch) -> torch.Tensor:
        """Forward pass using PyG batch object.

        Convenience method for use with PyG DataLoader.

        Args:
            batch: PyG Batch object with x, edge_index, edge_attr, batch, cell_features.

        Returns:
            Predicted pIC50 values, shape (batch_size, 1).
        """
        return self.forward(
            x=batch.x,
            edge_index=batch.edge_index,
            edge_attr=batch.edge_attr,
            batch=batch.batch,
            cell_features=batch.cell_features,
        )

    @classmethod
    def from_config(cls, config: DeepSenseConfig = None) -> 'DeepSense':
        """Create DeepSense model from configuration.

        Args:
            config: DeepSenseConfig or None for defaults.

        Returns:
            DeepSense model instance.
        """
        if config is None:
            config = DEFAULT_CONFIG

        return cls(
            atom_dim=config.atom_dim,
            bond_dim=config.bond_dim,
            hidden_dim=config.mpnn.hidden_dim,
            num_steps=config.mpnn.message_steps,
            num_heads=config.transformer.num_attention_heads,
            transformer_dense_dim=config.transformer.dense_dim,
            num_genes=config.cnn.num_genes,
            num_omics=config.cnn.num_omics,
            mlp_dense_units=config.mlp.dense_units,
            mlp_hidden_units=config.mlp.hidden_units,
            mlp_dropout=config.mlp.dropout_rate,
        )

    def count_parameters(self) -> int:
        """Count total trainable parameters.

        Returns:
            Number of trainable parameters.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

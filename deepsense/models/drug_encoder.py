"""Drug Encoder module using MPNN and Transformer.

This module encodes molecular graphs into fixed-size embeddings
using Message Passing Neural Networks followed by a Transformer encoder.
"""

import torch
import torch.nn as nn

from deepsense.models.layers.mpnn import MPNNLayer
from deepsense.models.layers.graph_transformer import GraphTransformerEncoder
from deepsense.config import DeepSenseConfig, DEFAULT_CONFIG


class DrugEncoder(nn.Module):
    """Drug Encoder for molecular graph embeddings.

    Combines MPNN for local message passing and Transformer for
    global attention-based aggregation.

    Architecture:
        SMILES -> Graph -> MPNN (4 steps) -> Transformer -> Drug Embedding

    Input:
        - x: Atom features, shape (total_atoms, atom_dim)
        - edge_index: Graph connectivity, shape (2, total_edges)
        - edge_attr: Bond features, shape (total_edges, bond_dim)
        - batch: Batch assignment, shape (total_atoms,)

    Output:
        - Drug embeddings, shape (batch_size, embed_dim)
    """

    def __init__(
        self,
        atom_dim: int = 29,
        bond_dim: int = 7,
        hidden_dim: int = 64,
        num_steps: int = 4,
        num_heads: int = 8,
        dense_dim: int = 512,
        dropout: float = 0.0,
    ):
        """Initialize DrugEncoder.

        Args:
            atom_dim: Dimension of atom features.
            bond_dim: Dimension of bond features.
            hidden_dim: Hidden dimension for MPNN and output embedding.
            num_steps: Number of message passing steps.
            num_heads: Number of attention heads in Transformer.
            dense_dim: Hidden dimension in Transformer FFN.
            dropout: Dropout rate.
        """
        super().__init__()

        self.atom_dim = atom_dim
        self.bond_dim = bond_dim
        self.hidden_dim = hidden_dim

        # MPNN for local message passing
        self.mpnn = MPNNLayer(
            atom_dim=atom_dim,
            bond_dim=bond_dim,
            hidden_dim=hidden_dim,
            num_steps=num_steps,
        )

        # Transformer for global attention
        self.transformer = GraphTransformerEncoder(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dense_dim=dense_dim,
            dropout=dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass of DrugEncoder.

        Args:
            x: Atom features, shape (total_atoms, atom_dim).
            edge_index: Graph connectivity, shape (2, total_edges).
            edge_attr: Bond features, shape (total_edges, bond_dim).
            batch: Batch assignment for each atom, shape (total_atoms,).

        Returns:
            Drug embeddings, shape (batch_size, hidden_dim).
        """
        # Message passing
        # (total_atoms, atom_dim) -> (total_atoms, hidden_dim)
        h = self.mpnn(x, edge_index, edge_attr)

        # Transformer with global attention
        # (total_atoms, hidden_dim) -> (batch_size, hidden_dim)
        drug_embedding = self.transformer(h, batch)

        return drug_embedding

    @property
    def output_dim(self) -> int:
        """Output embedding dimension."""
        return self.hidden_dim

    @classmethod
    def from_config(cls, config: DeepSenseConfig = None) -> 'DrugEncoder':
        """Create DrugEncoder from configuration.

        Args:
            config: DeepSenseConfig or None for defaults.

        Returns:
            DrugEncoder instance.
        """
        if config is None:
            config = DEFAULT_CONFIG

        return cls(
            atom_dim=config.atom_dim,
            bond_dim=config.bond_dim,
            hidden_dim=config.mpnn.hidden_dim,
            num_steps=config.mpnn.message_steps,
            num_heads=config.transformer.num_attention_heads,
            dense_dim=config.transformer.dense_dim,
            dropout=config.transformer.dropout,
        )

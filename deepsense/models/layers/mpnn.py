"""Message Passing Neural Network layer with GRU updates.

This module implements the MPNN layer that iteratively aggregates
neighbor information using EdgeNetwork and updates node states
using a GRU cell.

Ported from the original TensorFlow implementation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from deepsense.models.layers.edge_network import EdgeNetwork
from deepsense.config import DEFAULT_CONFIG


class MPNNLayer(nn.Module):
    """Message Passing Neural Network layer.

    Performs iterative message passing with GRU-based state updates.

    Algorithm:
        1. Pad atom features to hidden_dim if needed
        2. For each step:
            a. Aggregate neighbor messages using EdgeNetwork
            b. Update node states using GRUCell

    Args:
        atom_dim: Dimension of input atom features.
        bond_dim: Dimension of bond features.
        hidden_dim: Hidden dimension for GRU (also output dimension).
        num_steps: Number of message passing iterations.
    """

    def __init__(
        self,
        atom_dim: int,
        bond_dim: int,
        hidden_dim: int = 64,
        num_steps: int = 4,
    ):
        """Initialize MPNNLayer.

        Args:
            atom_dim: Dimension of input atom features.
            bond_dim: Dimension of bond features.
            hidden_dim: Hidden dimension for message passing and output.
            num_steps: Number of message passing steps.
        """
        super().__init__()
        self.atom_dim = atom_dim
        self.bond_dim = bond_dim
        self.hidden_dim = hidden_dim
        self.num_steps = num_steps

        # Calculate padding needed
        self.pad_length = max(0, hidden_dim - atom_dim)

        # EdgeNetwork operates on padded dimension
        self.edge_network = EdgeNetwork(
            atom_dim=atom_dim + self.pad_length,
            bond_dim=bond_dim,
        )

        # GRU cell for state updates
        # Input: aggregated messages (hidden_dim)
        # Hidden: current node state (hidden_dim)
        self.gru_cell = nn.GRUCell(
            input_size=atom_dim + self.pad_length,
            hidden_size=atom_dim + self.pad_length,
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass of MPNN.

        Args:
            x: Node features, shape (num_nodes, atom_dim).
            edge_index: Graph connectivity, shape (2, num_edges).
            edge_attr: Edge features, shape (num_edges, bond_dim).

        Returns:
            Updated node features, shape (num_nodes, hidden_dim).
        """
        # Pad atom features to hidden_dim
        if self.pad_length > 0:
            padding = torch.zeros(
                x.size(0),
                self.pad_length,
                device=x.device,
                dtype=x.dtype,
            )
            h = torch.cat([x, padding], dim=-1)
        else:
            h = x

        # Perform message passing steps
        for step in range(self.num_steps):
            # Aggregate messages from neighbors
            messages = self.edge_network(h, edge_index, edge_attr)

            # Update node states using GRU
            # GRUCell: (input, hidden) -> new_hidden
            h = self.gru_cell(messages, h)

        return h

    @classmethod
    def from_config(cls, config=None):
        """Create MPNNLayer from configuration.

        Args:
            config: DeepSenseConfig or None for defaults.

        Returns:
            MPNNLayer instance.
        """
        if config is None:
            config = DEFAULT_CONFIG

        return cls(
            atom_dim=config.atom_dim,
            bond_dim=config.bond_dim,
            hidden_dim=config.mpnn.hidden_dim,
            num_steps=config.mpnn.message_steps,
        )

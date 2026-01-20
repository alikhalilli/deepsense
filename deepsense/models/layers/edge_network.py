"""Edge Network layer using PyTorch Geometric MessagePassing.

The EdgeNetwork transforms bond features into per-edge transformation matrices
and applies them to neighbor node features during message passing.

Ported from the original TensorFlow implementation.
"""

import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing


class EdgeNetwork(MessagePassing):
    """Edge Network layer for message passing neural networks.

    Transforms bond features into atom-atom transformation matrices and
    uses them to compute messages from neighbors.

    Mathematical formulation:
        W_e = Linear(edge_attr)  # shape: (num_edges, atom_dim * atom_dim)
        W_e = reshape(W_e, (num_edges, atom_dim, atom_dim))
        m_ij = W_e @ x_j  # message from j to i
        h_i = sum_j(m_ij)  # aggregate messages

    Args:
        atom_dim: Dimension of atom features.
        bond_dim: Dimension of bond features.
    """

    def __init__(self, atom_dim: int, bond_dim: int):
        """Initialize EdgeNetwork.

        Args:
            atom_dim: Dimension of atom (node) features.
            bond_dim: Dimension of bond (edge) features.
        """
        super().__init__(aggr='add')  # Sum aggregation
        self.atom_dim = atom_dim
        self.bond_dim = bond_dim

        # Linear transformation: bond_features -> transformation matrix
        # Output shape: (bond_dim) -> (atom_dim * atom_dim)
        self.edge_transform = nn.Linear(bond_dim, atom_dim * atom_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass of EdgeNetwork.

        Args:
            x: Node features, shape (num_nodes, atom_dim).
            edge_index: Graph connectivity, shape (2, num_edges).
            edge_attr: Edge features, shape (num_edges, bond_dim).

        Returns:
            Aggregated node features, shape (num_nodes, atom_dim).
        """
        # Propagate messages
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        """Compute messages from neighbors.

        Args:
            x_j: Source node features for each edge, shape (num_edges, atom_dim).
            edge_attr: Edge features, shape (num_edges, bond_dim).

        Returns:
            Messages, shape (num_edges, atom_dim).
        """
        # Transform edge features to transformation matrices
        # (num_edges, bond_dim) -> (num_edges, atom_dim * atom_dim)
        W = self.edge_transform(edge_attr)

        # Reshape to (num_edges, atom_dim, atom_dim)
        W = W.view(-1, self.atom_dim, self.atom_dim)

        # Apply transformation: W @ x_j
        # x_j: (num_edges, atom_dim) -> (num_edges, atom_dim, 1)
        x_j = x_j.unsqueeze(-1)

        # Batch matrix multiplication: (num_edges, atom_dim, atom_dim) @ (num_edges, atom_dim, 1)
        # -> (num_edges, atom_dim, 1)
        transformed = torch.bmm(W, x_j)

        # Squeeze back to (num_edges, atom_dim)
        return transformed.squeeze(-1)

    def update(self, aggr_out: torch.Tensor) -> torch.Tensor:
        """Update node features after aggregation.

        For EdgeNetwork, we simply return the aggregated messages without
        additional transformation.

        Args:
            aggr_out: Aggregated messages, shape (num_nodes, atom_dim).

        Returns:
            Updated node features, shape (num_nodes, atom_dim).
        """
        return aggr_out

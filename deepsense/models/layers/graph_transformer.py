"""Graph Transformer Encoder for molecular graph embeddings.

This module implements a Transformer encoder that operates on molecular graphs,
converting the variable-size node features into fixed-size graph embeddings.

Ported from the original TensorFlow implementation.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from deepsense.config import DEFAULT_CONFIG


def to_dense_batch(
    x: torch.Tensor,
    batch: torch.Tensor,
    max_num_nodes: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert batched node features to dense padded tensor.

    This is similar to PyG's to_dense_batch but implemented here for clarity.

    Args:
        x: Node features, shape (total_nodes, feature_dim).
        batch: Batch assignment for each node, shape (total_nodes,).
        max_num_nodes: Maximum number of nodes per graph. If None, uses the
            maximum from the current batch.

    Returns:
        Tuple of:
            - Padded tensor, shape (batch_size, max_num_nodes, feature_dim)
            - Mask tensor, shape (batch_size, max_num_nodes), True for valid nodes
    """
    batch_size = int(batch.max()) + 1
    feature_dim = x.size(1)

    # Count nodes per graph
    num_nodes = torch.zeros(batch_size, dtype=torch.long, device=x.device)
    num_nodes.scatter_add_(0, batch, torch.ones_like(batch))

    if max_num_nodes is None:
        max_num_nodes = int(num_nodes.max())

    # Create output tensors
    out = torch.zeros(batch_size, max_num_nodes, feature_dim, device=x.device, dtype=x.dtype)
    mask = torch.zeros(batch_size, max_num_nodes, dtype=torch.bool, device=x.device)

    # Compute position of each node within its graph
    cum_nodes = torch.cat([torch.zeros(1, device=x.device, dtype=torch.long), num_nodes.cumsum(0)[:-1]])
    idx = torch.arange(x.size(0), device=x.device) - cum_nodes[batch]

    # Fill in the tensors
    out[batch, idx] = x
    mask[batch, idx] = True

    return out, mask


class GraphTransformerEncoder(nn.Module):
    """Transformer Encoder for graph-level embeddings.

    Converts variable-size node features into fixed-size graph embeddings
    using multi-head self-attention.

    Architecture:
        1. Convert batched nodes to padded tensor
        2. Multi-head self-attention with padding mask
        3. Add & LayerNorm
        4. Feed-forward network
        5. Add & LayerNorm
        6. Global average pooling (over non-padded nodes)

    Args:
        embed_dim: Embedding dimension (input and output).
        num_heads: Number of attention heads.
        dense_dim: Hidden dimension of feed-forward network.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        embed_dim: int = 64,
        num_heads: int = 8,
        dense_dim: int = 512,
        dropout: float = 0.0,
    ):
        """Initialize GraphTransformerEncoder.

        Args:
            embed_dim: Embedding dimension.
            num_heads: Number of attention heads.
            dense_dim: Hidden dimension of FFN.
            dropout: Dropout rate.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dense_dim = dense_dim

        # Multi-head self-attention
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, dense_dim),
            nn.ReLU(),
            nn.Linear(dense_dim, embed_dim),
        )

        # Layer normalization
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass of GraphTransformerEncoder.

        Args:
            x: Node features from MPNN, shape (total_nodes, embed_dim).
            batch: Batch assignment for each node, shape (total_nodes,).

        Returns:
            Graph embeddings, shape (batch_size, embed_dim).
        """
        # Convert to dense padded tensor
        # x_padded: (batch_size, max_nodes, embed_dim)
        # mask: (batch_size, max_nodes), True for valid nodes
        x_padded, mask = to_dense_batch(x, batch)

        # Create attention mask (True = masked/ignored)
        # PyTorch attention expects key_padding_mask where True means "ignore this position"
        attn_mask = ~mask  # Invert: True for padded positions

        # Self-attention
        # Query, Key, Value are all the same (self-attention)
        attn_output, _ = self.attention(
            query=x_padded,
            key=x_padded,
            value=x_padded,
            key_padding_mask=attn_mask,
            need_weights=False,
        )

        # Add & Norm
        x_norm = self.norm1(x_padded + self.dropout(attn_output))

        # Feed-forward network
        ffn_output = self.ffn(x_norm)

        # Add & Norm
        x_out = self.norm2(x_norm + self.dropout(ffn_output))

        # Global average pooling over valid nodes
        # Mask invalid positions before averaging
        mask_expanded = mask.unsqueeze(-1).float()  # (batch_size, max_nodes, 1)
        x_masked = x_out * mask_expanded
        sum_features = x_masked.sum(dim=1)  # (batch_size, embed_dim)
        num_valid = mask.sum(dim=1, keepdim=True).float()  # (batch_size, 1)
        graph_embedding = sum_features / num_valid.clamp(min=1)  # Avoid division by zero

        return graph_embedding

    @classmethod
    def from_config(cls, config=None):
        """Create GraphTransformerEncoder from configuration.

        Args:
            config: DeepSenseConfig or None for defaults.

        Returns:
            GraphTransformerEncoder instance.
        """
        if config is None:
            config = DEFAULT_CONFIG

        return cls(
            embed_dim=config.transformer.embed_dim,
            num_heads=config.transformer.num_attention_heads,
            dense_dim=config.transformer.dense_dim,
            dropout=config.transformer.dropout,
        )

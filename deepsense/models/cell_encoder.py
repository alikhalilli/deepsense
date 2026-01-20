"""Cell Line Encoder using Convolutional Neural Networks.

This module encodes cell line multi-omics features into fixed-size embeddings
using a CNN architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from deepsense.config import DeepSenseConfig, DEFAULT_CONFIG


class CellLineEncoder(nn.Module):
    """Cell Line Encoder using CNN for multi-omics features.

    Processes cell line features (gene expression, mutation, methylation,
    copy number variation) arranged by KEGG pathway ordering.

    Architecture:
        Input -> Conv2D(32, 4x1) -> Conv2D(64, 4x1) -> BatchNorm -> GlobalAvgPool

    Input shape: (batch_size, num_genes, num_omics) = (batch, 740, 4)
    Output shape: (batch_size, output_dim) = (batch, 64)

    Note: PyTorch uses channels-first format (N, C, H, W), while TensorFlow
    uses channels-last (N, H, W, C). We handle this in the forward pass.
    """

    def __init__(
        self,
        num_genes: int = 740,
        num_omics: int = 4,
        conv1_filters: int = 32,
        conv1_kernel: tuple = (4, 1),
        conv2_filters: int = 64,
        conv2_kernel: tuple = (4, 1),
    ):
        """Initialize CellLineEncoder.

        Args:
            num_genes: Number of genes (pathway-ordered). Default 740 for KEGG.
            num_omics: Number of omics types. Default 4 (Exp, Mut, Met, Cnv).
            conv1_filters: Number of filters in first conv layer.
            conv1_kernel: Kernel size for first conv layer (height, width).
            conv2_filters: Number of filters in second conv layer.
            conv2_kernel: Kernel size for second conv layer.
        """
        super().__init__()

        self.num_genes = num_genes
        self.num_omics = num_omics
        self._output_dim = conv2_filters

        # First convolutional layer
        # Input: (batch, 1, num_genes, num_omics)
        # Output: (batch, conv1_filters, num_genes - kernel[0] + 1, num_omics - kernel[1] + 1)
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=conv1_filters,
            kernel_size=conv1_kernel,
            padding=0,
        )

        # Second convolutional layer
        self.conv2 = nn.Conv2d(
            in_channels=conv1_filters,
            out_channels=conv2_filters,
            kernel_size=conv2_kernel,
            padding=0,
        )

        # Batch normalization
        self.bn = nn.BatchNorm2d(conv2_filters)

        # Global average pooling is handled in forward pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of CellLineEncoder.

        Args:
            x: Cell line features, shape (batch_size, num_genes, num_omics).

        Returns:
            Cell line embeddings, shape (batch_size, output_dim).
        """
        # Add channel dimension: (batch, num_genes, num_omics) -> (batch, 1, num_genes, num_omics)
        if x.dim() == 3:
            x = x.unsqueeze(1)

        # Conv layers
        x = self.conv1(x)  # (batch, 32, H', W')
        x = self.conv2(x)  # (batch, 64, H'', W'')

        # Batch normalization
        x = self.bn(x)

        # Global average pooling over spatial dimensions
        # (batch, channels, H, W) -> (batch, channels)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.squeeze(-1).squeeze(-1)

        return x

    @property
    def output_dim(self) -> int:
        """Output embedding dimension."""
        return self._output_dim

    @classmethod
    def from_config(cls, config: DeepSenseConfig = None) -> 'CellLineEncoder':
        """Create CellLineEncoder from configuration.

        Args:
            config: DeepSenseConfig or None for defaults.

        Returns:
            CellLineEncoder instance.
        """
        if config is None:
            config = DEFAULT_CONFIG

        return cls(
            conv1_filters=config.cnn.conv1_filters,
            conv1_kernel=config.cnn.conv1_kernel_size,
            conv2_filters=config.cnn.conv2_filters,
            conv2_kernel=config.cnn.conv2_kernel_size,
        )

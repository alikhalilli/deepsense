"""
DeepSense: A Hybrid Graph Neural Network Framework for Cancer Drug Response Prediction.

DeepSense integrates Message Passing Neural Networks (MPNNs) with Transformer attention
for drug molecular encoding, and Convolutional Neural Networks (CNNs) for multi-omics
cell line representation.

Example:
    >>> from deepsense.models import DeepSense
    >>> from deepsense.config import DeepSenseConfig
    >>> config = DeepSenseConfig()
    >>> model = DeepSense(config)
"""

__version__ = "1.0.0"
__author__ = "Ali Khalilli"
__email__ = "research@khalilli.ai"
__license__ = "MIT"

from deepsense.config import (
    AtomFeaturizerConfig,
    BondFeaturizerConfig,
    CNNConfig,
    DeepSenseConfig,
    MLPConfig,
    MPNNConfig,
    TrainingConfig,
    TransformerConfig,
)

__all__ = [
    # Version info
    "__version__",
    "__author__",
    "__email__",
    "__license__",
    # Configuration
    "DeepSenseConfig",
    "AtomFeaturizerConfig",
    "BondFeaturizerConfig",
    "MPNNConfig",
    "TransformerConfig",
    "CNNConfig",
    "MLPConfig",
    "TrainingConfig",
]

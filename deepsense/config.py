"""Configuration dataclasses for DeepSense."""

from dataclasses import dataclass, field
from typing import Set, Tuple, Optional


@dataclass(frozen=True)
class AtomFeaturizerConfig:
    """Configuration for atom featurization.

    Atom features are one-hot encoded based on these allowable sets.
    Total dimension = len(symbol) + len(n_valence) + len(n_hydrogens) + len(hybridization)
                    = 13 + 7 + 5 + 4 = 29
    """
    symbol: Set[str] = field(default_factory=lambda: {
        'B', 'Br', 'C', 'Ca', 'Cl', 'F', 'H', 'I', 'N', 'Na', 'O', 'P', 'S'
    })
    n_valence: Set[int] = field(default_factory=lambda: {0, 1, 2, 3, 4, 5, 6})
    n_hydrogens: Set[int] = field(default_factory=lambda: {0, 1, 2, 3, 4})
    hybridization: Set[str] = field(default_factory=lambda: {'s', 'sp', 'sp2', 'sp3'})

    @property
    def dim(self) -> int:
        """Total dimension of atom features."""
        return len(self.symbol) + len(self.n_valence) + len(self.n_hydrogens) + len(self.hybridization)


@dataclass(frozen=True)
class BondFeaturizerConfig:
    """Configuration for bond featurization.

    Bond features are one-hot encoded based on these allowable sets.
    An additional dimension is added for self-loops (no bond).
    Total dimension = len(bond_type) + len(conjugated) + 1 (self-loop)
                    = 4 + 2 + 1 = 7
    """
    bond_type: Set[str] = field(default_factory=lambda: {'single', 'double', 'triple', 'aromatic'})
    conjugated: Set[bool] = field(default_factory=lambda: {True, False})

    @property
    def dim(self) -> int:
        """Total dimension of bond features (including self-loop indicator)."""
        return len(self.bond_type) + len(self.conjugated) + 1  # +1 for self-loop


@dataclass
class MPNNConfig:
    """Configuration for Message Passing Neural Network."""
    message_units: int = 64
    message_steps: int = 4

    @property
    def hidden_dim(self) -> int:
        """Hidden dimension for message passing (same as message_units)."""
        return self.message_units


@dataclass
class TransformerConfig:
    """Configuration for Transformer Encoder."""
    num_attention_heads: int = 8
    embed_dim: int = 64
    dense_dim: int = 512
    dropout: float = 0.0


@dataclass
class CNNConfig:
    """Configuration for Cell Line CNN encoder.

    Two convolutional layers followed by batch normalization and global average pooling.
    """
    num_genes: int = 740  # Default for KEGG pathways
    num_omics: int = 4    # Expression, Mutation, Methylation, CNV
    conv1_filters: int = 32
    conv1_kernel_size: Tuple[int, int] = (4, 1)
    conv2_filters: int = 64
    conv2_kernel_size: Tuple[int, int] = (4, 1)

    @property
    def output_dim(self) -> int:
        """Output dimension after global average pooling."""
        return self.conv2_filters


@dataclass
class MLPConfig:
    """Configuration for MLP fusion head."""
    dense_units: int = 512
    hidden_units: int = 128
    dropout_rate: float = 0.2
    output_units: int = 1


@dataclass
class TrainingConfig:
    """Configuration for training."""
    batch_size: int = 64
    epochs: int = 50
    learning_rate: float = 0.001
    random_state: int = 42

    # Data split ratios
    train_ratio: float = 0.729  # 72.9%
    val_ratio: float = 0.171   # 17.1%
    test_ratio: float = 0.10   # 10%

    # Binary classification threshold for pIC50
    binary_threshold: float = 6.0


@dataclass
class DeepSenseConfig:
    """Complete configuration for DeepSense model."""
    atom_featurizer: AtomFeaturizerConfig = field(default_factory=AtomFeaturizerConfig)
    bond_featurizer: BondFeaturizerConfig = field(default_factory=BondFeaturizerConfig)
    mpnn: MPNNConfig = field(default_factory=MPNNConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    cnn: CNNConfig = field(default_factory=CNNConfig)
    mlp: MLPConfig = field(default_factory=MLPConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    @property
    def atom_dim(self) -> int:
        """Dimension of atom features."""
        return self.atom_featurizer.dim

    @property
    def bond_dim(self) -> int:
        """Dimension of bond features."""
        return self.bond_featurizer.dim

    @property
    def drug_embedding_dim(self) -> int:
        """Output dimension of drug encoder."""
        return self.transformer.embed_dim

    @property
    def cell_embedding_dim(self) -> int:
        """Output dimension of cell line encoder."""
        return self.cnn.output_dim


# Default configuration instance
DEFAULT_CONFIG = DeepSenseConfig()

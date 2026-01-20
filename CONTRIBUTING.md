# Contributing to DeepSense

Thank you for your interest in contributing to DeepSense! This document provides guidelines and information for contributors.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Making Changes](#making-changes)
- [Submitting Changes](#submitting-changes)
- [Coding Standards](#coding-standards)
- [Testing](#testing)
- [Documentation](#documentation)

## Code of Conduct

This project adheres to a code of conduct. By participating, you are expected to uphold this code. Please be respectful and constructive in all interactions.

## Getting Started

1. **Fork the repository** on GitHub
2. **Clone your fork** locally:
   ```bash
   git clone https://github.com/YOUR_USERNAME/deepsense.git
   cd deepsense
   ```
3. **Add the upstream remote**:
   ```bash
   git remote add upstream https://github.com/alikhalilli/deepsense.git
   ```

## Development Setup

### Prerequisites

- Python 3.10+
- CUDA 11.8+ (for GPU development) or Apple Silicon

### Installation

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install in development mode with all dependencies
pip install -e ".[dev,visualization]"

# Install pre-commit hooks
pre-commit install
```

### Verifying Setup

```bash
# Run tests
pytest tests/

# Check code style
black --check deepsense/
isort --check-only deepsense/
flake8 deepsense/

# Type checking
mypy deepsense/
```

## Making Changes

### Branching Strategy

- `main` - stable release branch
- `develop` - development branch (submit PRs here)
- Feature branches: `feature/your-feature-name`
- Bug fixes: `fix/bug-description`

### Creating a Feature Branch

```bash
# Sync with upstream
git fetch upstream
git checkout develop
git merge upstream/develop

# Create feature branch
git checkout -b feature/your-feature-name
```

### Commit Messages

Follow the [Conventional Commits](https://www.conventionalcommits.org/) specification:

```
<type>(<scope>): <description>

[optional body]

[optional footer]
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting, etc.)
- `refactor`: Code refactoring
- `test`: Adding or updating tests
- `chore`: Maintenance tasks

**Examples:**
```
feat(mpnn): add edge dropout for regularization
fix(training): resolve memory leak in data loader
docs(readme): update installation instructions
```

## Submitting Changes

### Pull Request Process

1. **Update your branch** with the latest upstream changes:
   ```bash
   git fetch upstream
   git rebase upstream/develop
   ```

2. **Run all checks** before submitting:
   ```bash
   # Format code
   black deepsense/ scripts/
   isort deepsense/ scripts/

   # Run tests
   pytest tests/ -v

   # Type check
   mypy deepsense/
   ```

3. **Push your branch**:
   ```bash
   git push origin feature/your-feature-name
   ```

4. **Create a Pull Request** on GitHub:
   - Target the `develop` branch
   - Provide a clear description of changes
   - Reference any related issues
   - Include test results if applicable

### PR Checklist

- [ ] Code follows project style guidelines
- [ ] Tests pass locally
- [ ] New features include tests
- [ ] Documentation is updated
- [ ] Commit messages follow conventions
- [ ] No merge conflicts with `develop`

## Coding Standards

### Python Style

- Follow [PEP 8](https://peps.python.org/pep-0008/)
- Use [Black](https://black.readthedocs.io/) for formatting (line length: 100)
- Use [isort](https://pycqa.github.io/isort/) for import sorting
- Use type hints for all function signatures

### Example

```python
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor


class ExampleLayer(nn.Module):
    """Brief description of the layer.

    Args:
        input_dim: Dimension of input features.
        output_dim: Dimension of output features.
        dropout: Dropout probability. Defaults to 0.1.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch_size, input_dim).

        Returns:
            Output tensor of shape (batch_size, output_dim).
        """
        return self.dropout(self.linear(x))
```

### Docstrings

Use [Google-style docstrings](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings):

```python
def function_name(param1: int, param2: str) -> bool:
    """Brief description of function.

    Longer description if needed, explaining the function's
    behavior, assumptions, and any important details.

    Args:
        param1: Description of param1.
        param2: Description of param2.

    Returns:
        Description of return value.

    Raises:
        ValueError: When param1 is negative.

    Example:
        >>> function_name(1, "test")
        True
    """
```

## Testing

### Running Tests

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=deepsense --cov-report=html

# Run specific test file
pytest tests/test_layers.py

# Run specific test
pytest tests/test_layers.py::test_edge_network
```

### Writing Tests

- Place tests in the `tests/` directory
- Mirror the source code structure
- Use descriptive test names
- Include edge cases

```python
import pytest
import torch

from deepsense.models.layers import EdgeNetwork


class TestEdgeNetwork:
    """Tests for EdgeNetwork layer."""

    @pytest.fixture
    def edge_network(self):
        """Create EdgeNetwork instance for testing."""
        return EdgeNetwork(atom_dim=29, bond_dim=7)

    def test_output_shape(self, edge_network):
        """Test that output has correct shape."""
        edge_attr = torch.randn(10, 7)
        output = edge_network(edge_attr)
        assert output.shape == (10, 29, 29)

    def test_zero_input(self, edge_network):
        """Test behavior with zero input."""
        edge_attr = torch.zeros(5, 7)
        output = edge_network(edge_attr)
        assert not torch.isnan(output).any()
```

## Documentation

### Updating Documentation

- Update docstrings for any modified functions/classes
- Update README.md for user-facing changes
- Update RESEARCH_REPORT.md for methodology changes
- Add examples for new features

### Building Documentation

```bash
# Install docs dependencies
pip install -e ".[docs]"

# Build docs (if using Sphinx)
cd docs/
make html
```

## Questions?

If you have questions about contributing, please:

1. Check existing [Issues](https://github.com/alikhalilli/deepsense/issues)
2. Open a new issue with the "question" label
3. Contact: research@khalilli.ai

Thank you for contributing to DeepSense!

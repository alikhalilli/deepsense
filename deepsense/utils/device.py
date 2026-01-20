"""Device utilities for Apple MPS and other accelerators.

This module provides utilities for selecting the appropriate device
(MPS, CUDA, or CPU) for PyTorch operations.
"""

import torch


def get_device() -> torch.device:
    """Get the best available device for PyTorch.

    Priority: MPS (Apple Silicon) > CUDA > CPU

    Returns:
        torch.device for the best available accelerator.
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def get_accelerator() -> str:
    """Get the accelerator string for PyTorch Lightning.

    Returns:
        Accelerator string: 'mps', 'gpu', or 'cpu'.
    """
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "gpu"
    else:
        return "cpu"


def clear_memory():
    """Clear GPU/MPS memory cache.

    Useful for freeing up memory during training.
    """
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_mps_available() -> bool:
    """Check if Apple MPS (Metal Performance Shaders) is available.

    Returns:
        True if MPS is available, False otherwise.
    """
    return torch.backends.mps.is_available()


def is_cuda_available() -> bool:
    """Check if NVIDIA CUDA is available.

    Returns:
        True if CUDA is available, False otherwise.
    """
    return torch.cuda.is_available()


def get_device_info() -> dict:
    """Get information about available devices.

    Returns:
        Dictionary with device availability and current device.
    """
    return {
        "mps_available": is_mps_available(),
        "cuda_available": is_cuda_available(),
        "current_device": str(get_device()),
        "accelerator": get_accelerator(),
    }

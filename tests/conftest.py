"""Pytest configuration and fixtures for calippo tests."""

import pathlib
import tempfile
from typing import Generator

import pytest
import torch


@pytest.fixture(scope="session")
def device() -> torch.device:
    """Default compute device (CPU for CI, CUDA if available)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="session")
def dtype() -> torch.dtype:
    """Default floating point precision for tests."""
    return torch.float32


@pytest.fixture(scope="session")
def temp_data_dir() -> Generator[pathlib.Path, None, None]:
    """Temporary directory for test data that cleans up after session."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield pathlib.Path(tmpdir)


@pytest.fixture
def seed() -> int:
    """Fixed seed for reproducibility."""
    return 42


@pytest.fixture(autouse=True)
def set_seed(seed: int) -> None:
    """Set random seeds before each test for reproducibility."""
    torch.manual_seed(seed)
    import numpy as np
    np.random.seed(seed)
    import random
    random.seed(seed)


# Mode configurations for testing
@pytest.fixture(params=[6, 12, 20])
def n_modes(request) -> int:
    """Parametrized number of modes for calibration tests."""
    return request.param


@pytest.fixture(params=["bell", "clements"])
def architecture(request) -> str:
    """Parametrized architecture type."""
    return request.param


@pytest.fixture
def synthetic_calibration_params() -> dict:
    """Default parameters for synthetic calibration generation."""
    return {
        "xtalk_ampl": 0.06,
        "decay_factor": 0.2,
        "noise": 0.05,
        "samples_per_param": 1.25,
    }

"""Pytest configuration and fixtures for calippo tests."""

import pathlib
import tempfile
from typing import Generator

import pytest
import torch

from calippo import simulation
from calippo.calibration import (
    TrainingConfig,
)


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


@pytest.fixture(scope="session", autouse=True)
def datasets_in_a_temporary_folder(temp_data_dir: pathlib.Path) -> Generator[None, None, None]:
    """The tests must not overwrite the datasets of the repository."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(simulation, "DATA_DIR", temp_data_dir)
        yield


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


# TrainingConfig fixtures with test-friendly defaults
@pytest.fixture
def training_config(seed: int, tmp_path: pathlib.Path) -> TrainingConfig:
    """TrainingConfig with fast test settings (low epochs, frequent checks)."""
    return TrainingConfig(
        max_epochs=100,
        check_interval=10,
        target_fidelity=0.99,
        initial_lr=1e-3,
        min_lr=1e-4,
        checkpoint_interval=50,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        min_checkpoint_epoch=10,
        min_checkpoint_fidelity=0.9,
        checkpoint_keep_last=2,
        escape_patience=10,
        max_escape_attempts=3,
        xt_check_interval=10,
        xt_early_epoch_threshold=20,
        xt_early_check_divisor=1,
        curriculum_nl_fidelity=0.95,
        curriculum_sigma_fidelity=0.9,
        overfit_patience=2,
        overfit_tol=1e-4,
        seed=seed,
    )

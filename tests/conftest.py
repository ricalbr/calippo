"""Pytest configuration and fixtures for calippo tests."""

import pathlib
import tempfile
from typing import Generator

import pytest
import torch

from calippo.calibration import (
    TrainingConfig,
    TrainingHyperparams,
    CheckpointConfig,
    EscapeConfig,
    CurriculumConfig,
    OverfitConfig,
    LRFinderConfig,
    ScalingConfig,
    ReproConfig,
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
def training_config(device: torch.device, seed: int) -> TrainingConfig:
    """TrainingConfig with fast test settings (low epochs, frequent checks)."""
    return TrainingConfig(
        hyperparams=TrainingHyperparams(
            max_epochs=100,
            check_interval=10,
            target_fidelity=0.99,
            initial_lr=1e-3,
            min_lr=1e-4,
            lr_scheduler_patience=5,
            verbose=False,
            device=device,
        ),
        checkpoint=CheckpointConfig(
            checkpoint_interval=50,
            checkpoint_dir="test_checkpoints/",
            min_checkpoint_epoch=10,
            min_checkpoint_fidelity=0.9,
            checkpoint_keep_last=2,
        ),
        escape=EscapeConfig(
            escape_patience=10,
            max_escape_attempts=3,
            xt_check_interval=10,
            xt_early_epoch_threshold=20,
            xt_early_check_divisor=1,
        ),
        curriculum=CurriculumConfig(
            curriculum_nl_fidelity=0.95,
            curriculum_sigma_fidelity=0.9,
        ),
        overfit=OverfitConfig(
            overfit_patience=2,
            overfit_tol=1e-4,
        ),
        lr_finder=LRFinderConfig(
            lr_finder_skip_params=100,
            lr_finder_small_batch_params=50,
            lr_finder_large_batch=32,
            lr_finder_small_batch=64,
            lr_finder_large_steps=5,
            lr_finder_small_steps=10,
        ),
        scaling=ScalingConfig(
            n_modes=6,
            lr_ref_n_modes=6,
            lr_ref_params=200,
            lr_ref_batch=640,
            lr_ref_base=1.48e-3,
            batch_ref_params=178,
            batch_ref_size=1000,
        ),
        repro=ReproConfig(
            seed=seed,
            batch_size=32,
            accumulation_steps=1,
        ),
    )


@pytest.fixture
def training_config_fast(device: torch.device, seed: int) -> TrainingConfig:
    """Minimal TrainingConfig for quick smoke tests."""
    return TrainingConfig(
        hyperparams=TrainingHyperparams(
            max_epochs=10,
            check_interval=5,
            target_fidelity=0.9,
            initial_lr=1e-2,
            min_lr=1e-3,
            lr_scheduler_patience=2,
            verbose=False,
            device=device,
        ),
        checkpoint=CheckpointConfig(
            checkpoint_interval=10,
            checkpoint_dir="test_checkpoints/",
            min_checkpoint_epoch=0,
            min_checkpoint_fidelity=0.5,
            checkpoint_keep_last=1,
        ),
        escape=EscapeConfig(
            escape_patience=3,
            max_escape_attempts=1,
            xt_check_interval=5,
            xt_early_epoch_threshold=5,
            xt_early_check_divisor=1,
        ),
        curriculum=CurriculumConfig(
            curriculum_nl_fidelity=0.8,
            curriculum_sigma_fidelity=0.7,
        ),
        overfit=OverfitConfig(
            overfit_patience=1,
            overfit_tol=1e-3,
        ),
        lr_finder=LRFinderConfig(
            lr_finder_skip_params=10,
            lr_finder_small_batch_params=5,
            lr_finder_large_batch=16,
            lr_finder_small_batch=32,
            lr_finder_large_steps=3,
            lr_finder_small_steps=5,
        ),
        scaling=ScalingConfig(
            n_modes=6,
            lr_ref_n_modes=6,
            lr_ref_params=200,
            lr_ref_batch=640,
            lr_ref_base=1.48e-3,
            batch_ref_params=178,
            batch_ref_size=1000,
        ),
        repro=ReproConfig(
            seed=seed,
            batch_size=16,
            accumulation_steps=1,
        ),
    )


@pytest.fixture
def training_config_n_modes(training_config: TrainingConfig, n_modes: int) -> TrainingConfig:
    """TrainingConfig adapted for specific n_modes."""
    training_config.scaling.n_modes = n_modes
    return training_config

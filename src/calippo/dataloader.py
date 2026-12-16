"""
Data loading utilities for UPP calibration.

This module provides a unified DataLoader class that handles:
- Loading experimental/synthetic data from pickle files
- Train/test splitting and preprocessing
- Batch size resolution (auto/optimal/full/explicit)
- Infinite minibatch iteration for training

Usage:
    # Simple usage - auto batch size
    loader = DataLoader.from_file("dataset.pkl", model=processor)
    for currents, targets in loader.train:
        ...

    # Explicit batch size
    loader = DataLoader.from_file("dataset.pkl", batch_size=512)

    # Full batch (batch_size=0)
    loader = DataLoader.from_file("dataset.pkl", batch_size=0)
"""

from __future__ import annotations

import pathlib
import pickle
from typing import TYPE_CHECKING, Iterator, Optional

import torch

if TYPE_CHECKING:
    from calippo.models.base import Mesh

from calippo.tools import (
    amplitude_fidelity,
    get_device,
    make_real_border,
    sinkhorn,
)
from calippo.train_logger import Log


def compute_optimal_batch_size(
    model: Mesh,
    train_samples: int,
    min_batch: int = 256,
    max_batch: int = 2048,
    target_updates_per_epoch: int = 30,
    reference_batch: int = 1000,
) -> int:
    """Compute optimal mini-batch size that scales with model complexity and dataset size.

    The batch size scales with:
    1. Model size: uses sqrt of parameter count ratio (sublinear scaling)
    2. Dataset size: target ~target_updates_per_epoch updates per epoch

    Uses the maximum of both scalings (both constraints must be satisfied).

    Parameters
    ----------
    model : Mesh
        Photonic processor model with training_parameters property.
    train_samples : int
        Number of training samples.
    min_batch : int, default=256
        Minimum batch size.
    max_batch : int, default=2048
        Maximum batch size.
    target_updates_per_epoch : int, default=30
        Target number of parameter updates per epoch.
    reference_batch : int, default=1000
        Reference batch size at reference model (N=6, ~178 params).

    Returns
    -------
    int
        Computed optimal batch size.
    """
    n_params = model.training_parameters
    reference_params = 178  # N=6 Bell: static(25) + xtalk(112) + nl(25) + sigma(15) = 177 ≈ 178
    param_scale = (n_params / reference_params) ** 0.5  # sqrt scaling
    batch_by_params = int(reference_batch * param_scale)

    batch_by_dataset = max(train_samples // target_updates_per_epoch, min_batch)

    batch = max(batch_by_params, batch_by_dataset)

    return min(max(batch, min_batch), max_batch)


class DataLoader:
    """Unified data loader for UPP calibration.

    Handles loading, preprocessing, splitting, and minibatch iteration.
    """

    def __init__(
        self,
        currents: torch.Tensor,
        targets: torch.Tensor,
        targets_th: torch.Tensor,
        train_ratio: float = 0.8,
        batch_size: int | None = None,
        model: Optional[Mesh] = None,
        shuffle: bool = True,
        device: torch.device | str | None = None,
        preprocess: bool = True,
    ):
        """
        Initialize DataLoader from pre-loaded tensors.

        Parameters
        ----------
        currents : torch.Tensor
            Input currents tensor of shape (N_samples, n_phases).
        targets : torch.Tensor
            Target unitary magnitudes of shape (N_samples, n_modes, n_modes).
        targets_th : torch.Tensor
            Theoretical target unitary of shape (N_samples, n_modes, n_modes).
        train_ratio : float, default=0.8
            Fraction of data to use for training.
        batch_size : int | None, default=None
            Mini-batch size: None = auto-compute (requires model), 0 = full batch, >0 = use value.
        model : Mesh, optional
            Photonic processor model for auto batch size computation.
        shuffle : bool, default=True
            Whether to shuffle data each epoch.
        device : torch.device | str, optional
            Device for tensors. If None, uses currents' device.
        preprocess : bool, default=True
            If True, apply Sinkhorn preprocessing to synthetic data.
            If False, use targets directly (for pre-processed or real experimental data).
        """
        if len(currents) != len(targets):
            raise ValueError("currents and targets must have the same length")
        if len(currents) == 0:
            raise ValueError("dataset must not be empty")
        if not 0 < train_ratio < 1:
            raise ValueError("train_ratio must be in (0, 1)")

        self.device = get_device(device) if device else currents.device
        self.currents = currents.to(self.device)
        self.targets = targets.to(self.device)
        self.targets_th = targets_th.to(self.device)
        self.train_ratio = train_ratio
        self.shuffle = shuffle
        self.model = model
        self.preprocess = preprocess

        # Split into train/test
        self._split_data()

        # Resolve batch size
        self.batch_size = self._resolve_batch_size(batch_size, model)

        # Create iterators
        self._train_iter = self._MinibatchIterator(
            self.train_currents, self.train_targets, self.batch_size, self.shuffle, self.device
        )
        self._test_iter = self._MinibatchIterator(
            self.test_currents, self.test_targets, self.batch_size, False, self.device
        )

    def _split_data(self):
        """Split data into train and test sets."""
        total_samples = len(self.currents)
        n_train = int(total_samples * self.train_ratio)

        if self.preprocess:
            # Synthetic data: preprocess targets with sinkhorn to match theoretical unitary
            u_th, *_ = make_real_border(self.targets_th)
            processed_targets = torch.sqrt(sinkhorn(self.targets)[0]).abs()
            baseline = amplitude_fidelity(u_th.abs(), processed_targets).mean().item()
        else:
            # Real experimental data or pre-processed: use targets directly
            u_th = self.targets_th
            processed_targets = self.targets.abs()
            baseline = None  # No theoretical baseline available
            Log.info("Skipping Sinkhorn preprocessing (preprocess=False)")

        Log.data_loaded(total_samples, n_train, total_samples - n_train, baseline)

        self.train_currents = self.currents[:n_train]
        self.train_targets = processed_targets[:n_train]
        self.test_currents = self.currents[n_train:]
        self.test_targets = processed_targets[n_train:]

    def _resolve_batch_size(self, batch_size: int | None, model: Optional[Mesh]) -> int:
        """Resolve batch size from config value."""
        train_samples = len(self.train_currents)
        if batch_size is None:
            if model is None:
                raise ValueError("model required for auto batch size (batch_size=None)")
            return compute_optimal_batch_size(model=model, train_samples=train_samples)
        elif batch_size == 0:
            return train_samples
        else:
            if batch_size <= 0:
                raise ValueError("batch_size must be positive")
            return min(batch_size, train_samples)

    @classmethod
    def from_file(
        cls,
        data_filepath: str | pathlib.Path,
        train_ratio: float = 0.8,
        batch_size: int | None = None,
        model: Optional[Mesh] = None,
        shuffle: bool = True,
        device: torch.device | str | None = None,
        preprocess: bool = True,
    ) -> DataLoader:
        """Create DataLoader from a pickle file.

        Parameters
        ----------
        data_filepath : str or pathlib.Path
            Path to the file containing experimental data (keys: u_the, u_exp, currents).
        train_ratio : float, default=0.8
            Fraction of data to use for training.
        batch_size : int | None, default=None
            Mini-batch size: None = auto-compute (requires model), 0 = full batch, >0 = use value.
        model : Mesh, optional
            Photonic processor model for auto batch size computation.
        shuffle : bool, default=True
            Whether to shuffle training data each epoch.
        device : torch.device | str, optional
            Device for tensors. If None, uses CUDA if available else CPU.
        preprocess : bool, default=True
            If True, apply Sinkhorn preprocessing to synthetic data.
            If False, use targets directly (for pre-processed or real experimental data).

        Returns
        -------
        DataLoader
            Initialized data loader with train/test split and iterators.
        """
        device = get_device(device)
        Log.info(f"Loading external experimental data from {data_filepath}...")
        with open(data_filepath, "rb") as f:
            data = pickle.load(f)
            u_the = data["u_the"]
            u_exp = data["u_exp"]
            currents = data["currents"]

        # Move to device
        u_the = u_the.to(device)
        u_exp = u_exp.to(device)
        currents = currents.to(device)

        return cls(
            currents=currents,
            targets=u_exp,
            targets_th=u_the,
            train_ratio=train_ratio,
            batch_size=batch_size,
            model=model,
            shuffle=shuffle,
            device=device,
            preprocess=preprocess,
        )

    @property
    def train(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Infinite iterator over training minibatches. Each epoch consumes every sample."""
        return self._train_iter

    @property
    def test(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Iterator over test minibatches (single pass, no shuffle)."""
        return self._test_iter

    def train_loader(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Alias for train property."""
        return self.train

    def test_loader(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Alias for test property."""
        return self.test

    def get_full_train(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Get full training set as single batch."""
        return self.train_currents, self.train_targets

    def get_full_test(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Get full test set as single batch."""
        return self.test_currents, self.test_targets

    def __len__(self) -> int:
        """Number of minibatches per epoch (training)."""
        return len(self._train_iter)

    def __repr__(self) -> str:
        return (
            f"DataLoader(train={len(self.train_currents)}, test={len(self.test_currents)}, "
            f"batch_size={self.batch_size}, shuffle={self.shuffle})"
        )

    class _MinibatchIterator:
        """Internal infinite minibatch iterator."""

        def __init__(
            self,
            currents: torch.Tensor,
            targets: torch.Tensor,
            batch_size: int,
            shuffle: bool,
            device: torch.device,
        ):
            if batch_size <= 0:
                raise ValueError("batch_size must be positive")
            self.currents = currents
            self.targets = targets
            self.batch_size = batch_size
            self.shuffle = shuffle
            self.device = device
            self.n_samples = len(currents)
            self.position = 0
            self._start_epoch()

        def _start_epoch(self):
            if self.shuffle:
                self.indices = torch.randperm(self.n_samples, device=self.device)
            else:
                self.indices = torch.arange(self.n_samples, device=self.device)
            self.position = 0

        def __iter__(self):
            return self

        def __next__(self):
            if self.position >= self.n_samples:
                self._start_epoch()

            end = min(self.position + self.batch_size, self.n_samples)
            idx = self.indices[self.position : end]
            self.position = end
            return self.currents[idx], self.targets[idx]

        def __len__(self):
            return (self.n_samples + self.batch_size - 1) // self.batch_size




if __name__ == "__main__":
    from calippo.models import Bell
    from calippo.tools import get_device
    from calippo.simulation import generate_synthetic_dataset

    device = get_device()

    # Generate test data
    cal_path, data_path = generate_synthetic_dataset(
        n_modes=6,
        num_samples=1000,
        xtalk_ampl=0.06,
        decay_factor=0.2,
        noise=0.05,
        dtype=torch.float32,
        arch="bell",
        seed=42,
    )

    # Test DataLoader.from_file with auto batch size
    processor = Bell(n_modes=6, non_linear=True, unbalanced_beam_splitters=True, dtype=torch.float32, device=device)
    loader = DataLoader.from_file(data_path, train_ratio=0.8, model=processor, device=device)
    print(f"Loader: {loader}")
    print(f"Train samples: {len(loader.train_currents)}")
    print(f"Test samples: {len(loader.test_currents)}")
    print(f"Batch size: {loader.batch_size}")
    print(f"Batches per epoch: {len(loader)}")

    # Test iteration
    for i, (currents, targets) in enumerate(loader.train):
        print(f"Train batch {i}: currents={currents.shape}, targets={targets.shape}")
        if i >= 2:
            break

    # Test test iteration
    for i, (currents, targets) in enumerate(loader.test):
        print(f"Test batch {i}: currents={currents.shape}, targets={targets.shape}")
        if i >= 1:
            break

    # Test full batch access
    train_full = loader.get_full_train()
    test_full = loader.get_full_test()
    print(f"Full train: {train_full[0].shape}, {train_full[1].shape}")
    print(f"Full test: {test_full[0].shape}, {test_full[1].shape}")

    # Test explicit batch size
    loader2 = DataLoader.from_file(data_path, train_ratio=0.8, batch_size=256, device=device)
    print(f"\nExplicit batch_size=256: {loader2}")

    # Test full batch (batch_size=0)
    loader3 = DataLoader.from_file(data_path, train_ratio=0.8, batch_size=0, device=device)
    print(f"Full batch (batch_size=0): {loader3}")

    print("\nDataLoader test passed!")

"""
Data loading utilities for UPP calibration.

This module provides a unified DataLoader class that handles:
- Loading experimental/synthetic data from pickle files
- Train/test splitting and preprocessing
- Batch size resolution (auto/optimal/full/explicit)
- Infinite minibatch iteration for training

Usage:
    # Simple usage - auto batch size
    loader = DataLoader.from_file("dataset.pkl", n_params=processor.training_parameters)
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
from typing import Iterator

import torch

from calippo.tools import (
    amplitude_fidelity,
    get_device,
    make_real_border,
    sinkhorn,
)
from calippo.train_logger import Log


class DataLoader:
    """Unified data loader for UPP calibration.

    Handles loading, preprocessing, splitting, and minibatch iteration.
    """

    def __init__(
        self,
        currents: torch.Tensor,
        targets: torch.Tensor,
        targets_th: torch.Tensor | None,
        train_ratio: float = 0.8,
        batch_size: int | None = None,
        n_params: int | None = None,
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
        targets_th : torch.Tensor | None
            Theoretical target unitary of shape (N_samples, n_modes, n_modes), only for the baseline fidelity in the
            log. None when there is none, as with random currents.
        train_ratio : float, default=0.8
            Fraction of data to use for training.
        batch_size : int | None, default=None
            Mini-batch size: None = auto-compute (requires n_params), 0 = full batch, >0 = use value.
        n_params : int, optional
            Number of training parameters.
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
        if batch_size is not None and batch_size < 0:
            raise ValueError("batch_size must be positive")
        if batch_size is None and n_params is None:
            raise ValueError("n_params required for auto batch size (batch_size=None)")

        self.device = get_device(device) if device else currents.device
        self.shuffle = shuffle
        currents, targets = currents.to(self.device), targets.to(self.device)
        n_train = int(len(currents) * train_ratio)

        baseline = None
        if preprocess:
            # Measured power -> amplitudes of the closest doubly stochastic matrix
            targets = torch.sqrt(sinkhorn(targets)[0]).abs()
            if targets_th is not None:
                u_th, *_ = make_real_border(targets_th.to(self.device))
                baseline = amplitude_fidelity(u_th.abs(), targets).mean().item()
        else:
            targets = targets.abs()
            Log.info("Skipping Sinkhorn preprocessing (preprocess=False)")
        Log.data_loaded(len(currents), n_train, len(currents) - n_train, baseline)

        self.train_currents, self.test_currents = currents[:n_train], currents[n_train:]
        self.train_targets, self.test_targets = targets[:n_train], targets[n_train:]

        if batch_size is None:  # grows with the square root of the number of parameters
            self.batch_size = min(max(int(1000 * (n_params / 200) ** 0.5), n_train // 30, 256), 2048)
        else:
            self.batch_size = min(batch_size or n_train, n_train)

        self._train_iter = self._MinibatchIterator(
            self.train_currents, self.train_targets, self.batch_size, shuffle, infinite=True
        )

    @classmethod
    def from_file(
        cls,
        data_filepath: str | pathlib.Path,
        train_ratio: float = 0.8,
        batch_size: int | None = None,
        n_params: int | None = None,
        shuffle: bool = True,
        device: torch.device | str | None = None,
        preprocess: bool = True,
    ) -> DataLoader:
        """Create DataLoader from a pickle file.

        Parameters
        ----------
        data_filepath : str or pathlib.Path
            Path to the file containing experimental data (keys: currents, u_exp and, if there is one, u_the).
        train_ratio : float, default=0.8
            Fraction of data to use for training.
        batch_size : int | None, default=None
            Mini-batch size: None = auto-compute (requires n_params), 0 = full batch, >0 = use value.
        n_params : int, optional
            Number of training parameters.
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

        return cls(
            currents=data["currents"],
            targets=data["u_exp"],
            targets_th=data.get("u_the"),
            train_ratio=train_ratio,
            batch_size=batch_size,
            n_params=n_params,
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
        """New iterator over the test minibatches (single pass, no shuffle)."""
        return self._MinibatchIterator(
            self.test_currents, self.test_targets, self.batch_size, shuffle=False, infinite=False
        )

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
        """Internal minibatch iterator (infinite for training, single-pass for test)."""

        def __init__(
            self, currents: torch.Tensor, targets: torch.Tensor, batch_size: int, shuffle: bool, infinite: bool
        ):
            self.currents = currents
            self.targets = targets
            self.batch_size = batch_size
            self.shuffle = shuffle
            self.infinite = infinite
            self.n_samples = len(currents)
            self._start_epoch()

        def _start_epoch(self):
            order = torch.randperm if self.shuffle else torch.arange
            self.indices = order(self.n_samples, device=self.currents.device)
            self.position = 0

        def __iter__(self):
            return self

        def __next__(self):
            if self.position >= self.n_samples:
                if self.infinite:
                    self._start_epoch()
                else:
                    raise StopIteration

            end = min(self.position + self.batch_size, self.n_samples)
            idx = self.indices[self.position : end]
            self.position = end
            return self.currents[idx], self.targets[idx]

        def __len__(self):
            return (self.n_samples + self.batch_size - 1) // self.batch_size

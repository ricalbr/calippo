"""Tests for the DataLoader class."""

import pathlib
import pickle

import pytest
import torch

from calippo.dataloader import DataLoader
from calippo.models import Bell, Clements
from calippo.simulation import generate_synthetic_dataset
from calippo.tools import get_device


# class TestComputeOptimalBatchSize:
#     """Tests for compute_optimal_batch_size function."""
#
#     @pytest.mark.parametrize("n_modes", [6, 12, 20])
#     @pytest.mark.parametrize("arch_cls", [Bell, Clements])
#     def test_compute_optimal_batch_size(self, n_modes: int, arch_cls, dtype: torch.dtype, device: torch.device):
#         """Test optimal batch size computation returns valid values."""
#         model = arch_cls(n_modes=n_modes, dtype=dtype, device=device, verbose=False)
#         train_samples = 10000
#         batch_size = compute_optimal_batch_size(model, train_samples)
#         assert 256 <= batch_size <= 2048
#         assert isinstance(batch_size, int)
#
#     def test_batch_size_scales_with_model(self, dtype: torch.dtype, device: torch.device):
#         """Test batch size increases with model size (sublinearly)."""
#         model6 = Bell(n_modes=6, dtype=dtype, device=device, verbose=False)
#         model20 = Bell(n_modes=20, dtype=dtype, device=device, verbose=False)
#
#         batch6 = compute_optimal_batch_size(model6, 10000)
#         batch20 = compute_optimal_batch_size(model20, 10000)
#
#         assert batch20 > batch6
#
#     def test_batch_size_scales_with_dataset(self, dtype: torch.dtype, device: torch.device):
#         """Test batch size increases with dataset size."""
#         model = Bell(n_modes=12, dtype=dtype, device=device, verbose=False)
#         batch_small = compute_optimal_batch_size(model, 1000)
#         batch_large = compute_optimal_batch_size(model, 50000)
#         assert batch_large >= batch_small


class TestDataLoaderInitialization:
    """Tests for DataLoader initialization."""

    @pytest.fixture
    def synthetic_data(self, tmp_path: pathlib.Path, dtype: torch.dtype, device: torch.device):
        """Generate synthetic data for testing."""
        cal_path, data_path = generate_synthetic_dataset(
            n_modes=6,
            arch="bell",
            dtype=dtype,
            seed=42,
        )
        return cal_path, data_path

    @pytest.mark.parametrize("n_modes", [6, 8, 12, 24])
    @pytest.mark.parametrize("arch", ["bell", "clements"])
    def test_from_file_auto_batch(self, n_modes: int, arch: str, dtype: torch.dtype, device: torch.device):
        """Test DataLoader.from_file with auto batch size."""
        cal_path, data_path = generate_synthetic_dataset(
            n_modes=n_modes,
            arch=arch,
            dtype=dtype,
            seed=42,
        )
        mesh_cls = Bell if arch == "bell" else Clements
        model = mesh_cls(n_modes=n_modes, dtype=dtype, device=device, verbose=False)

        loader = DataLoader.from_file(data_path, n_params=model.training_parameters, device=device)
        assert loader.batch_size > 0
        assert len(loader.train_currents) > 0
        assert len(loader.test_currents) > 0

    @pytest.mark.parametrize("batch_size", [64, 256, 512])
    def test_from_file_explicit_batch(self, batch_size: int, dtype: torch.dtype, device: torch.device):
        """Test DataLoader.from_file with explicit batch size."""
        cal_path, data_path = generate_synthetic_dataset(n_modes=6, arch="bell", dtype=dtype, seed=42)
        loader = DataLoader.from_file(data_path, batch_size=batch_size, device=device)
        # Batch size is clamped to training set size
        assert loader.batch_size == min(batch_size, len(loader.train_currents))

    def test_from_file_batch_size_clamped(self, dtype: torch.dtype, device: torch.device):
        """Test batch size larger than dataset is clamped."""
        cal_path, data_path = generate_synthetic_dataset(n_modes=6, arch="bell", dtype=dtype, seed=42)
        loader = DataLoader.from_file(data_path, batch_size=10000, device=device)
        assert loader.batch_size == len(loader.train_currents)

    def test_from_file_full_batch(self, dtype: torch.dtype, device: torch.device):
        """Test DataLoader.from_file with full batch (batch_size=0)."""
        cal_path, data_path = generate_synthetic_dataset(n_modes=6, arch="bell", dtype=dtype, seed=42)
        loader = DataLoader.from_file(data_path, batch_size=0, device=device)
        assert loader.batch_size == len(loader.train_currents)

    def test_from_file_invalid_batch_size(self, dtype: torch.dtype, device: torch.device):
        """Test DataLoader.from_file rejects invalid batch size."""
        cal_path, data_path = generate_synthetic_dataset(n_modes=6, arch="bell", dtype=dtype, seed=42)
        with pytest.raises(ValueError, match="batch_size must be positive"):
            DataLoader.from_file(data_path, batch_size=-1, device=device)

    def test_from_file_auto_requires_nparams(self, dtype: torch.dtype, device: torch.device):
        """Test DataLoader.from_file with auto batch requires n_params."""
        cal_path, data_path = generate_synthetic_dataset(n_modes=6, arch="bell", dtype=dtype, seed=42)
        with pytest.raises(ValueError, match="n_params required for auto batch size"):
            DataLoader.from_file(data_path, batch_size=None, n_params=None, device=device)


class TestDataLoaderIteration:
    """Tests for DataLoader iteration."""

    @pytest.fixture
    def loader(self, dtype: torch.dtype, device: torch.device):
        """Create a DataLoader for testing."""
        cal_path, data_path = generate_synthetic_dataset(n_modes=6, arch="bell", dtype=dtype, seed=42)
        model = Bell(n_modes=6, dtype=dtype, device=device, verbose=False)
        return DataLoader.from_file(data_path, n_params=model.training_parameters, device=device, batch_size=256)

    def test_train_iteration(self, loader: DataLoader):
        """Test training iterator yields correct shapes."""
        for i, (currents, targets) in enumerate(loader.train):
            assert currents.shape[1] == loader.train_currents.shape[1]
            assert targets.shape[1:] == loader.train_targets.shape[1:]
            assert currents.shape[0] <= loader.batch_size
            assert targets.shape[0] == currents.shape[0]
            if i >= 3:
                break

    def test_test_iteration(self, loader: DataLoader):
        """Test test iterator yields correct shapes."""
        for i, (currents, targets) in enumerate(loader.test):
            assert currents.shape[1] == loader.test_currents.shape[1]
            assert targets.shape[1:] == loader.test_targets.shape[1:]
            assert currents.shape[0] <= loader.batch_size
            assert targets.shape[0] == currents.shape[0]
            if i >= 2:
                break

    def test_train_infinite(self, loader: DataLoader):
        """Test training iterator is infinite (restarts epochs)."""
        n_batches_per_epoch = len(loader)
        # Iterate through more than one epoch
        for i, _ in enumerate(loader.train):
            if i >= n_batches_per_epoch * 2:
                break
        assert i >= n_batches_per_epoch * 2 - 1

    # def test_test_finite(self, loader: DataLoader):
    #     """Test test iterator is finite (single pass)."""
    #     # Create fresh iterator each time via test_loader()
    #     batches1 = list(loader.test_loader())
    #     batches2 = list(loader.test_loader())
    #     assert len(batches1) == len(loader._test_iter)
    #     assert len(batches1) == len(batches2)  # Should be reproducible

    def test_get_full_train(self, loader: DataLoader):
        """Test get_full_train returns all training data."""
        currents, targets = loader.get_full_train()
        assert currents.shape == loader.train_currents.shape
        assert targets.shape == loader.train_targets.shape
        assert torch.allclose(currents, loader.train_currents)
        assert torch.allclose(targets, loader.train_targets)

    def test_get_full_test(self, loader: DataLoader):
        """Test get_full_test returns all test data."""
        currents, targets = loader.get_full_test()
        assert currents.shape == loader.test_currents.shape
        assert targets.shape == loader.test_targets.shape
        assert torch.allclose(currents, loader.test_currents)
        assert torch.allclose(targets, loader.test_targets)

    def test_len(self, loader: DataLoader):
        """Test __len__ returns batches per epoch."""
        assert len(loader) == len(loader._train_iter)

    def test_repr(self, loader: DataLoader):
        """Test __repr__ contains useful info."""
        repr_str = repr(loader)
        assert "DataLoader" in repr_str
        assert str(loader.batch_size) in repr_str


class TestDataLoaderDataIntegrity:
    """Tests for data integrity and preprocessing."""

    @pytest.mark.parametrize("n_modes", [6, 8, 12, 24])
    @pytest.mark.parametrize("arch", ["bell", "clements"])
    def test_targets_processed(self, n_modes: int, arch: str, dtype: torch.dtype, device: torch.device):
        """Test targets are processed (real border + sinkhorn + sqrt + abs)."""
        cal_path, data_path = generate_synthetic_dataset(
            n_modes=n_modes,
            arch=arch,
            dtype=dtype,
            seed=42,
        )
        mesh_cls = Bell if arch == "bell" else Clements
        model = mesh_cls(n_modes=n_modes, dtype=dtype, device=device, verbose=False)
        loader = DataLoader.from_file(data_path, n_params=model.training_parameters, device=device, batch_size=256)

        # Targets should be real, non-negative (magnitudes)
        assert not loader.train_targets.is_complex()
        assert (loader.train_targets >= 0).all()
        assert not loader.test_targets.is_complex()
        assert (loader.test_targets >= 0).all()

        # Targets should have reasonable magnitude values (0 to ~1)
        assert (loader.train_targets <= 1.0 + 1e-6).all()
        assert (loader.test_targets <= 1.0 + 1e-6).all()

    @pytest.mark.parametrize("n_modes", [6, 8, 12, 24])
    @pytest.mark.parametrize("arch", ["bell", "clements"])
    def test_train_test_split_ratio(self, n_modes: int, arch: str, dtype: torch.dtype, device: torch.device):
        """Test train/test split respects ratio."""
        cal_path, data_path = generate_synthetic_dataset(
            n_modes=n_modes,
            arch=arch,
            dtype=dtype,
            seed=42,
        )
        mesh_cls = Bell if arch == "bell" else Clements
        model = mesh_cls(n_modes=n_modes, dtype=dtype, device=device, verbose=False)

        for train_ratio in [0.7, 0.8, 0.9]:
            loader = DataLoader.from_file(
                data_path, n_params=model.training_parameters, device=device, train_ratio=train_ratio, batch_size=256
            )
            total = len(loader.train_currents) + len(loader.test_currents)
            train_frac = len(loader.train_currents) / total
            assert abs(train_frac - train_ratio) < 0.02

    def test_shuffle_train_not_test(self, dtype: torch.dtype, device: torch.device):
        """Test training data is shuffled but test is not."""
        cal_path, data_path = generate_synthetic_dataset(n_modes=6, arch="bell", dtype=dtype, seed=42)
        model = Bell(n_modes=6, dtype=dtype, device=device, verbose=False)
        loader = DataLoader.from_file(
            data_path, n_params=model.training_parameters, device=device, batch_size=256, shuffle=True
        )

        # Get two epochs of training data
        epoch1 = []
        epoch2 = []
        for i, (currents, _) in enumerate(loader.train):
            epoch1.append(currents)
            if i >= len(loader) - 1:
                break
        for i, (currents, _) in enumerate(loader.train):
            epoch2.append(currents)
            if i >= len(loader) - 1:
                break

        # First batch should differ (shuffled)
        assert not torch.allclose(epoch1[0], epoch2[0])

        # Test data should be consistent (each access gives a fresh iterator)
        test1 = list(loader.test)
        test2 = list(loader.test)
        assert len(test1) == len(test2) > 0
        for (c1, _), (c2, _) in zip(test1, test2):
            assert torch.allclose(c1, c2)

    def test_no_shuffle(self, dtype: torch.dtype, device: torch.device):
        """Test shuffle=False gives consistent order."""
        cal_path, data_path = generate_synthetic_dataset(n_modes=6, arch="bell", dtype=dtype, seed=42)
        model = Bell(n_modes=6, dtype=dtype, device=device, verbose=False)
        loader = DataLoader.from_file(
            data_path, n_params=model.training_parameters, device=device, batch_size=256, shuffle=False
        )

        epoch1 = []
        epoch2 = []
        for i, (currents, _) in enumerate(loader.train):
            epoch1.append(currents)
            if i >= len(loader) - 1:
                break
        for i, (currents, _) in enumerate(loader.train):
            epoch2.append(currents)
            if i >= len(loader) - 1:
                break

        # Should be identical
        for c1, c2 in zip(epoch1, epoch2):
            assert torch.allclose(c1, c2)


class TestDataLoaderEdgeCases:
    """Tests for edge cases."""

    def test_small_dataset(self, dtype: torch.dtype, device: torch.device):
        """Test DataLoader with very small dataset."""
        cal_path, data_path = generate_synthetic_dataset(n_modes=6, arch="bell", num_samples=100, dtype=dtype, seed=42)
        model = Bell(n_modes=6, dtype=dtype, device=device, verbose=False)
        loader = DataLoader.from_file(data_path, n_params=model.training_parameters, device=device, batch_size=32)
        assert len(loader.train_currents) > 0
        assert len(loader.test_currents) > 0

    def test_batch_size_larger_than_dataset(self, dtype: torch.dtype, device: torch.device):
        """Test batch_size larger than dataset is handled."""
        cal_path, data_path = generate_synthetic_dataset(n_modes=6, arch="bell", num_samples=100, dtype=dtype, seed=42)
        model = Bell(n_modes=6, dtype=dtype, device=device, verbose=False)
        loader = DataLoader.from_file(data_path, n_params=model.training_parameters, device=device, batch_size=1000)
        # Should clamp to dataset size
        assert loader.batch_size <= len(loader.train_currents)

    def test_device_mismatch_handled(self, dtype: torch.dtype):
        """Test DataLoader handles device correctly."""
        cal_path, data_path = generate_synthetic_dataset(n_modes=6, arch="bell", dtype=dtype, seed=42)
        # Load on CPU even if CUDA available
        loader = DataLoader.from_file(data_path, device="cpu", batch_size=256)
        assert loader.device.type == "cpu"
        assert loader.train_currents.device.type == "cpu"


class TestDataLoaderDirectInit:
    """Tests for direct DataLoader initialization (not from_file)."""

    def test_direct_init(self, dtype: torch.dtype, device: torch.device):
        """Test direct DataLoader initialization with tensors."""
        n_modes = 6
        n_phases = n_modes * (n_modes - 1)
        n_samples = 1000

        currents = torch.rand(n_samples, n_phases, dtype=dtype, device=device) * 10
        targets = torch.rand(n_samples, n_modes, n_modes, dtype=dtype, device=device)
        targets_th = torch.rand(n_samples, n_modes, n_modes, dtype=torch.complex64, device=device)

        model = Bell(n_modes=n_modes, dtype=dtype, device=device, verbose=False)
        loader = DataLoader(
            currents=currents,
            targets=targets,
            targets_th=targets_th,
            train_ratio=0.8,
            batch_size=256,
            n_params=model.training_parameters,
            device=device,
        )
        assert len(loader.train_currents) == 800
        assert len(loader.test_currents) == 200

    def test_direct_init_validation(self, dtype: torch.dtype, device: torch.device):
        """Test direct DataLoader initialization validates inputs."""
        n_modes = 6
        n_phases = n_modes * (n_modes - 1)
        currents = torch.rand(100, n_phases, dtype=dtype, device=device)
        targets = torch.rand(99, n_modes, n_modes, dtype=dtype, device=device)  # Wrong length
        targets_th = torch.rand(100, n_modes, n_modes, dtype=torch.complex64, device=device)

        model = Bell(n_modes=n_modes, dtype=dtype, device=device, verbose=False)
        with pytest.raises(ValueError, match="same length"):
            DataLoader(
                currents=currents,
                targets=targets,
                targets_th=targets_th,
                n_params=model.training_parameters,
                device=device,
            )

        # Empty dataset
        with pytest.raises(ValueError, match="must not be empty"):
            DataLoader(
                currents=torch.empty(0, n_phases, dtype=dtype, device=device),
                targets=torch.empty(0, n_modes, n_modes, dtype=dtype, device=device),
                targets_th=torch.empty(0, n_modes, n_modes, dtype=torch.complex64, device=device),
                n_params=model.training_parameters,
                device=device,
            )

    def test_measured_file_without_targets(self, tmp_path, dtype: torch.dtype, capsys):
        """Random currents have no target matrix."""
        data = {"currents": 10 * torch.rand(100, 36, dtype=dtype), "u_exp": torch.rand(100, 6, 6, dtype=dtype)}
        with open(tmp_path / "data.pkl", "wb") as f:
            pickle.dump(data, f)
        loader = DataLoader.from_file(tmp_path / "data.pkl", batch_size=0, device="cpu")
        assert loader.train_currents.shape == (80, 36)
        assert "aseline" not in capsys.readouterr().out

"""Tests for synthetic data generation and calibration."""

import pathlib
import pickle

import pytest
import torch

from calippo.simulation import generate_random_calibration, generate_random_currents, generate_synthetic_dataset
from calippo.models import Bell, Clements
from calippo.tools import amplitude_fidelity, get_device


class TestGenerateRandomCalibration:
    """Tests for generate_random_calibration function."""

    @pytest.mark.parametrize("n_modes", [6, 12, 20])
    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_generate_random_calibration_shapes(self, n_modes: int, arch_cls, dtype: torch.dtype, device: torch.device):
        """Test generated calibration has correct shapes."""
        model = arch_cls(
            n_modes=n_modes,
            non_linear=True,
            unbalanced_beam_splitters=True,
            dtype=dtype,
            device=device,
            verbose=False,
        )
        sp, xt, nl, sigma = generate_random_calibration(model, xtalk_ampl=0.06, decay_factor=0.2, noise=0.05)
        assert sp.shape == (model.n_phases,)
        assert xt.shape == (model.n_phases, model.n_phases)
        assert nl.shape == (model.n_phases,)
        assert sigma.shape == (model.n_phases // 2,)

    @pytest.mark.parametrize("n_modes", [6, 12])
    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_generate_random_calibration_masks_respected(
        self, n_modes: int, arch_cls, dtype: torch.dtype, device: torch.device
    ):
        """Test generated calibration respects architecture masks."""
        model = arch_cls(
            n_modes=n_modes,
            non_linear=True,
            unbalanced_beam_splitters=True,
            dtype=dtype,
            device=device,
            verbose=False,
        )
        sp, xt, nl, sigma = generate_random_calibration(model, xtalk_ampl=0.06, decay_factor=0.2, noise=0.05)

        # Static phases masked
        assert torch.allclose(sp * (~model.static_phases_mask.bool()), torch.zeros_like(sp), atol=1e-6)
        # # Xtalk masked
        # assert torch.allclose(xt * (~model.xtalk_mask), torch.zeros_like(xt), atol=1e-6)
        # # NL factor masked
        # assert torch.allclose(nl * (~model.static_phases_mask.bool()), torch.zeros_like(nl), atol=1e-6)

    @pytest.mark.parametrize("n_modes", [6, 12])
    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_generate_random_calibration_sign_consistency(
        self, n_modes: int, arch_cls, dtype: torch.dtype, device: torch.device
    ):
        """Test xtalk sign matches xtalk_sign matrix."""
        model = arch_cls(
            n_modes=n_modes,
            non_linear=True,
            unbalanced_beam_splitters=True,
            dtype=dtype,
            device=device,
            verbose=False,
        )
        sp, xt, nl, sigma = generate_random_calibration(model, xtalk_ampl=0.06, decay_factor=0.2, noise=0.05)

        signed = (xt * model.xtalk_sign).view(-1)
        assert (signed[model.xtalk_sign_free] < 0).any()  # these depend on the errors of the chip
        signed[model.xtalk_sign_free] = 0
        assert (signed >= 0).all(), "Xtalk signs don't match expected pattern"


class TestPlausibleChip:
    """The random calibrations look like the measured chips."""

    @staticmethod
    def _chip(arch_cls, n_modes, **kwargs):
        model = arch_cls(
            n_modes, non_linear=True, unbalanced_beam_splitters=True, dtype=torch.float64, device="cpu", verbose=False
        )
        return model, *generate_random_calibration(model, **kwargs)

    @pytest.mark.parametrize("n_modes", [6, 24])
    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_crosstalk(self, arch_cls, n_modes):
        model, _, xtalk, _, _ = self._chip(arch_cls, n_modes)
        assert (xtalk[~model.xtalk_mask] == 0).all()
        wrong = (xtalk * model.xtalk_sign < 0).flatten().nonzero()
        assert torch.isin(wrong, model.xtalk_sign_free).all()
        ideal = model.compute_crosstalk_matrix(n_modes)
        error = (xtalk / ideal - 1).abs()
        near, far = ideal.abs() > 0.5 * ideal.max(), (ideal != 0) & (ideal.abs() < 0.05 * ideal.max())
        assert 0.01 < error[near].mean() < 0.06
        assert error[far].mean() > 2 * error[near].mean()  # differences of two almost equal amounts of heat

    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_no_noise_gives_the_ideal_matrix(self, arch_cls):
        model, _, xtalk, _, _ = self._chip(arch_cls, 6, noise=0.0, xtalk_ampl=0.05, decay_factor=0.3, falloff=2.0)
        torch.testing.assert_close(xtalk, model.compute_crosstalk_matrix(6, 0.05, 0.3, 2.0))

    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_non_linear_factors(self, arch_cls):
        model, _, _, nl_factor, _ = self._chip(arch_cls, 12, nl_ampl=0.5)
        used = nl_factor[model.static_phases_mask]
        assert (nl_factor[~model.static_phases_mask] == 0).all()
        assert (used > 0).all()
        assert (used * 2 * torch.pi / 0.093).mean().item() == pytest.approx(0.5, rel=0.05)

    def test_beam_splitters_change_in_regions(self):
        _, _, _, _, sigma = self._chip(Bell, 24)
        ratio = torch.cos(sigma) ** 2
        assert 0.45 <= ratio.min() < 0.49 and 0.51 < ratio.max() <= 0.55
        next_to = (ratio[1:] - ratio[:-1]).abs().median()  # consecutive beam splitters are in the same column
        assert next_to < 0.3 * (ratio[torch.randperm(len(ratio))] - ratio).abs().median()

    def test_static_phases_add_up_along_the_light_path(self):
        model, phases, _, _, _ = self._chip(Clements, 24)
        internal, external = phases.chunk(2)
        external = external[model.static_phases_mask.chunk(2)[1]]
        concentration = [torch.polar(torch.ones_like(p), p).mean().abs().item() for p in (internal, external)]
        assert concentration[0] > 0.6 and concentration[1] < 0.2  # 1: all equal, 0: uniform


class TestGenerateRandomCurrents:
    """Tests for generate_random_currents function."""

    @pytest.mark.parametrize("n_modes", [6, 12, 20])
    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_generate_random_currents_single(self, n_modes: int, arch_cls, dtype: torch.dtype, device: torch.device):
        """Test single current vector generation."""
        model = arch_cls(n_modes=n_modes, dtype=dtype, device=device, verbose=False)
        current_ampl = 10.0
        currents = generate_random_currents(model, current_ampl)
        assert currents.shape == (model.n_phases,)
        assert (currents >= 0).all() and (currents <= current_ampl).all()

    @pytest.mark.parametrize("n_modes", [6, 12])
    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_generate_random_currents_batch(self, n_modes: int, arch_cls, dtype: torch.dtype, device: torch.device):
        """Test batched current generation."""
        model = arch_cls(n_modes=n_modes, dtype=dtype, device=device, verbose=False)
        current_ampl = 10.0
        batch_size = 32
        currents = generate_random_currents(model, current_ampl, batch_size=batch_size)
        assert currents.shape == (batch_size, model.n_phases)
        assert (currents >= 0).all() and (currents <= current_ampl).all()

    def test_generate_random_currents_distribution(self, dtype: torch.dtype, device: torch.device):
        """Test current distribution is sqrt-uniform (more low currents)."""
        model = Bell(n_modes=6, dtype=dtype, device=device, verbose=False)
        current_ampl = 10.0
        n_samples = 10000
        currents = generate_random_currents(model, current_ampl, batch_size=n_samples)

        # Mean should be ~2/3 * current_ampl for sqrt-uniform distribution
        expected_mean = 2 / 3 * current_ampl
        actual_mean = currents.mean().item()
        assert abs(actual_mean - expected_mean) / expected_mean < 0.05, f"Mean {actual_mean:.3f} != {expected_mean:.3f}"


class TestGenerateSyntheticDataset:
    """Tests for generate_synthetic_dataset function."""

    @pytest.mark.parametrize("n_modes", [6, 12])
    @pytest.mark.parametrize("arch", ["bell", "clements"])
    def test_generate_synthetic_dataset_creates_files(
        self, n_modes: int, arch: str, dtype: torch.dtype, tmp_path: pathlib.Path
    ):
        """Test dataset generation creates expected files."""
        cal_path, data_path = generate_synthetic_dataset(
            n_modes=n_modes,
            arch=arch,
            dtype=dtype,
            seed=42,
        )
        assert cal_path.exists(), f"Calibration file not created: {cal_path}"
        assert data_path.exists(), f"Dataset file not created: {data_path}"

    @pytest.mark.parametrize("n_modes", [6, 12])
    @pytest.mark.parametrize("arch", ["bell", "clements"])
    def test_generate_synthetic_dataset_content(self, n_modes: int, arch: str, dtype: torch.dtype):
        """Test dataset content has correct structure and shapes."""
        cal_path, data_path = generate_synthetic_dataset(
            n_modes=n_modes,
            arch=arch,
            dtype=dtype,
            seed=42,
        )

        # Load and verify calibration
        import pickle

        with open(cal_path, "rb") as f:
            cal = pickle.load(f)
        assert cal["N"] == n_modes
        assert cal["n_heaters"] == n_modes * (n_modes - 1)
        assert "static_phases" in cal
        assert "xt_matrix" in cal
        assert "nl_factor" in cal
        assert "sigma" in cal

        # Load and verify dataset
        with open(data_path, "rb") as f:
            data = pickle.load(f)
        assert "u_the" in data
        assert "u_exp" in data
        assert "currents" in data
        assert data["u_the"].shape[0] == data["u_exp"].shape[0] == data["currents"].shape[0]
        assert data["currents"].shape[1] == n_modes * (n_modes - 1)

    @pytest.mark.parametrize("n_modes", [6, 12])
    @pytest.mark.parametrize("arch", ["bell", "clements"])
    def test_generate_synthetic_dataset_fidelity(
        self, n_modes: int, arch: str, dtype: torch.dtype, device: torch.device
    ):
        """Test generated dataset has reasonable baseline fidelity."""
        cal_path, data_path = generate_synthetic_dataset(
            n_modes=n_modes,
            arch=arch,
            dtype=dtype,
            seed=42,
        )

        # Load dataset
        import pickle

        with open(data_path, "rb") as f:
            data = pickle.load(f)

        u_the = data["u_the"].to(device)
        u_exp = data["u_exp"].to(device)

        # Compute baseline fidelity
        u_the_mag = torch.abs(u_the)
        u_exp_mag = torch.sqrt(u_exp)
        fid = amplitude_fidelity(u_the_mag, u_exp_mag).mean().item()

        # Should have some correlation but not perfect due to noise/cross-talk
        assert 0.3 < fid < 0.95, f"Baseline fidelity {fid:.4f} outside expected range for N={n_modes}"

    @pytest.mark.parametrize("n_modes", [6, 12])
    @pytest.mark.parametrize("arch", ["bell", "clements"])
    def test_generate_synthetic_dataset_reproducible(
        self, n_modes: int, arch: str, dtype: torch.dtype, tmp_path: pathlib.Path
    ):
        """Test dataset generation is reproducible with same seed."""
        cal_path1, data_path1 = generate_synthetic_dataset(
            n_modes=n_modes,
            arch=arch,
            dtype=dtype,
            seed=123,
        )
        cal_path2, data_path2 = generate_synthetic_dataset(
            n_modes=n_modes,
            arch=arch,
            dtype=dtype,
            seed=123,
        )

        import pickle

        with open(cal_path1, "rb") as f1, open(cal_path2, "rb") as f2:
            cal1 = pickle.load(f1)
            cal2 = pickle.load(f2)
        with open(data_path1, "rb") as f1, open(data_path2, "rb") as f2:
            data1 = pickle.load(f1)
            data2 = pickle.load(f2)

        assert torch.allclose(torch.tensor(cal1["static_phases"]), torch.tensor(cal2["static_phases"]))
        assert torch.allclose(torch.tensor(cal1["xt_matrix"]), torch.tensor(cal2["xt_matrix"]))
        assert torch.allclose(torch.tensor(data1["u_the"]), torch.tensor(data2["u_the"]))
        assert torch.allclose(torch.tensor(data1["u_exp"]), torch.tensor(data2["u_exp"]))
        assert torch.allclose(torch.tensor(data1["currents"]), torch.tensor(data2["currents"]))

    def test_generate_synthetic_dataset_custom_params(self, dtype: torch.dtype, tmp_path: pathlib.Path):
        """Test dataset generation with custom parameters."""
        cal_path, data_path = generate_synthetic_dataset(
            n_modes=8,
            arch="bell",
            num_samples=500,
            xtalk_ampl=0.08,
            decay_factor=0.3,
            noise=0.1,
            dtype=dtype,
            seed=999,
        )
        assert cal_path.exists()
        assert data_path.exists()

        import pickle

        with open(data_path, "rb") as f:
            data = pickle.load(f)
        assert data["u_the"].shape[0] == 500

    def test_folder(self, tmp_path, temp_data_dir):
        """Same files as in the default folder, which is not touched."""
        default = generate_synthetic_dataset(6, seed=1)
        before = [path.stat().st_mtime_ns for path in default]
        for path, path_default in zip(generate_synthetic_dataset(6, seed=1, folder=str(tmp_path)), default):
            assert path.relative_to(tmp_path) == path_default.relative_to(temp_data_dir)
            with open(path, "rb") as f, open(path_default, "rb") as f_default:
                new, expected = pickle.load(f), pickle.load(f_default)
            assert new.keys() == expected.keys()
            for key, value in new.items():
                assert torch.equal(torch.as_tensor(value), torch.as_tensor(expected[key])), key
        assert [path.stat().st_mtime_ns for path in default] == before


class TestSyntheticDatasetIntegration:
    """Integration tests using synthetic data with models."""

    @pytest.mark.parametrize("n_modes", [6, 12])
    @pytest.mark.parametrize("arch", ["bell", "clements"])
    def test_synthetic_data_loadable_by_model(self, n_modes: int, arch: str, dtype: torch.dtype, device: torch.device):
        """Test synthetic data can be loaded and used by corresponding model."""
        cal_path, data_path = generate_synthetic_dataset(
            n_modes=n_modes,
            arch=arch,
            dtype=dtype,
            seed=42,
        )

        mesh_cls = Bell if arch == "bell" else Clements
        model = mesh_cls(
            n_modes=n_modes,
            calibration_file=str(cal_path),
            non_linear=True,
            unbalanced_beam_splitters=True,
            dtype=dtype,
            device=device,
            verbose=False,
        )

        # Load dataset
        import pickle

        with open(data_path, "rb") as f:
            data = pickle.load(f)

        currents = data["currents"].to(device)
        u_exp = data["u_exp"].to(device)

        # Forward pass
        U_pred = model(currents)

        # Check fidelity
        fid = amplitude_fidelity(torch.sqrt(u_exp), U_pred).mean().item()
        assert fid > 0.9, f"Model fidelity on its own calibration data too low: {fid:.4f}"


class TestDataGenerationEdgeCases:
    """Tests for edge cases in data generation."""

    def test_n_modes_2(self, dtype: torch.dtype, device: torch.device):
        """Test minimum mode count (N=2)."""
        cal_path, data_path = generate_synthetic_dataset(
            n_modes=2,
            arch="bell",
            dtype=dtype,
            seed=42,
        )
        assert cal_path.exists()
        assert data_path.exists()

        import pickle

        with open(data_path, "rb") as f:
            data = pickle.load(f)
        # N=2: n_phases = 2*1 = 2
        assert data["currents"].shape[1] == 2

    def test_generate_synthetic_dataset_no_noise(self, dtype: torch.dtype, device: torch.device, temp_data_dir):
        """``noise`` is how much the heaters differ from each other: without it the heat is exactly the nominal one. The
        static phases are still random, because they are what a calibration has to find."""
        cal_path, data_path = generate_synthetic_dataset(n_modes=6, arch="bell", noise=0.0, dtype=dtype, seed=42)
        assert temp_data_dir in data_path.parents and temp_data_dir in cal_path.parents  # not in the repository
        model = Bell(6, non_linear=True, unbalanced_beam_splitters=True, dtype=dtype, device=device, verbose=False)
        model.load_calibration(cal_path)
        torch.testing.assert_close(model.xtalk.detach(), model.compute_crosstalk_matrix(6, dtype=dtype, device=device))
        nl_factor = model.nl_factor.detach()[model.static_phases_mask]
        torch.testing.assert_close(nl_factor, nl_factor[:1].expand_as(nl_factor))
        assert model.static_phases.detach()[model.static_phases_mask].std() > 0.5

        with open(data_path, "rb") as f:
            data = pickle.load(f)
        with torch.no_grad():
            torch.testing.assert_close(
                model(data["currents"].to(device)) ** 2, data["u_exp"].to(device), atol=1e-5, rtol=0
            )
        assert amplitude_fidelity(data["u_the"].abs(), data["u_exp"].sqrt()).mean() < 0.95  # not calibrated yet


def test_redundant_dataset(tmp_path):
    """A heater on every waveguide: the calibration written with the dataset predicts it."""
    cal_path, data_path = generate_synthetic_dataset(6, num_samples=50, seed=1, folder=tmp_path, redundant=True)
    data = pickle.loads(data_path.read_bytes())
    assert data["currents"].shape == (50, 36)
    settings = {"non_linear": True, "unbalanced_beam_splitters": True, "dtype": torch.float32, "device": "cpu"}
    model = Bell(6, str(cal_path), verbose=False, redundant=True, **settings)
    assert (model.nl_factor > 0).all()
    torch.testing.assert_close(model(data["currents"]).detach() ** 2, data["u_exp"], atol=1e-5, rtol=1e-4)

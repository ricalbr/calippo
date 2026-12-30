"""Tests for the photonic processor models (Bell and Clements)."""

import pytest
import torch

from calippo.models import Bell, Clements
from calippo.models.base import Propagation
from calippo.simulation import generate_random_calibration
from calippo.tools import get_haar_unitary, make_real_border, fidelity, amplitude_fidelity


class TestModelInitialization:
    """Tests for model initialization and basic properties."""

    @pytest.mark.parametrize("n_modes", [6, 8, 12, 20])
    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_initialization(self, n_modes: int, arch_cls, dtype: torch.dtype, device: torch.device):
        """Test that models initialize correctly for various mode counts."""
        model = arch_cls(
            n_modes=n_modes,
            non_linear=True,
            unbalanced_beam_splitters=True,
            dtype=dtype,
            device=device,
            verbose=False,
        )
        assert model.n_modes == n_modes
        assert model.n_phases == n_modes * (n_modes - 1)
        assert model.n_used_phases == (n_modes - 1) ** 2
        assert model.non_linear is True
        assert model.unbalanced_beam_splitters is True
        assert model.dtype == dtype
        assert model.device.type == device.type

    @pytest.mark.parametrize("n_modes", [6, 12, 20])
    def test_architecture_name(self, n_modes: int, dtype: torch.dtype, device: torch.device):
        """Test architecture property returns correct name."""
        bell = Bell(n_modes=n_modes, dtype=dtype, device=device, verbose=False)
        clements = Clements(n_modes=n_modes, dtype=dtype, device=device, verbose=False)
        assert bell.architecture == "Bell"
        assert clements.architecture == "Clements"

    def test_odd_modes_raises(self, dtype: torch.dtype, device: torch.device):
        """Test that odd n_modes is adjusted to even."""
        # Should not raise, but adjust
        model = Bell(n_modes=7, dtype=dtype, device=device, verbose=False)
        assert model.n_modes == 6


class TestModelParameters:
    """Tests for model parameter counting and masks."""

    @pytest.mark.parametrize("n_modes", [6, 12, 20])
    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_training_parameters_count(self, n_modes: int, arch_cls, dtype: torch.dtype, device: torch.device):
        """Test training_parameters property counts correctly."""
        model = arch_cls(
            n_modes=n_modes,
            non_linear=True,
            unbalanced_beam_splitters=True,
            dtype=dtype,
            device=device,
            verbose=False,
        )
        # Expected count based on actual implementation:
        # - static_phases: only used (masked) phases are trainable
        # - xtalk: all non-zero elements in the mask
        # - nl_factor: used phases when non_linear is True
        # - sigma: half the phases when unbalanced_beam_splitters is True
        expected = int(model.static_phases_mask.sum().item())
        expected += int(model.xtalk_mask.sum().item())
        if model.non_linear:
            expected += int(model.static_phases_mask.sum().item())
        if model.unbalanced_beam_splitters:
            expected += model.n_phases // 2
        assert model.training_parameters > 0
        assert model.training_parameters == expected

    @pytest.mark.parametrize("n_modes", [6, 12, 20])
    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_masks_shape(self, n_modes: int, arch_cls, dtype: torch.dtype, device: torch.device):
        """Test mask shapes are correct."""
        model = arch_cls(n_modes=n_modes, dtype=dtype, device=device, verbose=False)
        assert model.static_phases_mask.shape == (model.n_phases,)
        assert model.xtalk_mask.shape == (model.n_phases, model.n_phases)
        assert model.xtalk_sign.shape == (model.n_phases, model.n_phases)


class TestForwardPropagation:
    """Tests for forward propagation and phase/current conversions."""

    @pytest.mark.parametrize("n_modes", [6, 8, 12, 20, 24, 32, 48])
    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_forward_shape(self, n_modes: int, arch_cls, dtype: torch.dtype, device: torch.device):
        """Test forward pass output shape."""
        model = arch_cls(
            n_modes=n_modes,
            non_linear=True,
            unbalanced_beam_splitters=True,
            dtype=dtype,
            device=device,
            verbose=False,
        )
        batch_size = 16
        currents = torch.rand(batch_size, model.n_phases, dtype=dtype, device=device) * 10
        U = model(currents)
        assert U.shape == (batch_size, n_modes, n_modes)
        assert U.dtype == model.dtype

    @pytest.mark.parametrize("n_modes", [6, 8, 12, 20, 24, 32, 48])
    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_forward_single_sample(self, n_modes: int, arch_cls, dtype: torch.dtype, device: torch.device):
        """Test forward pass with single sample (1D input)."""
        model = arch_cls(
            n_modes=n_modes,
            non_linear=True,
            unbalanced_beam_splitters=True,
            dtype=dtype,
            device=device,
            verbose=False,
        )
        currents = torch.rand((1, model.n_phases), dtype=dtype, device=device) * 10
        U = model(currents)
        assert U.shape == (1, n_modes, n_modes)

    @pytest.mark.parametrize("n_modes", [6, 8, 12, 20, 24, 32, 48])
    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_phases_from_currents(self, n_modes: int, arch_cls, dtype: torch.dtype, device: torch.device):
        """Test current to phase conversion."""
        model = arch_cls(
            n_modes=n_modes,
            non_linear=True,
            unbalanced_beam_splitters=True,
            dtype=dtype,
            device=device,
            verbose=False,
        )
        currents = torch.rand(8, model.n_phases, dtype=dtype, device=device) * 10
        phases = model.phases_from_currents(currents)
        assert phases.shape == (8, model.n_phases)
        assert (phases >= 0).all() and (phases < 2 * torch.pi).all()

    @pytest.mark.parametrize("n_modes", [6, 8, 12, 20, 24, 32, 48])
    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_U_from_phases(self, n_modes: int, arch_cls, dtype: torch.dtype, device: torch.device):
        """Test phase to unitary conversion."""
        model = arch_cls(
            n_modes=n_modes,
            non_linear=True,
            unbalanced_beam_splitters=True,
            dtype=dtype,
            device=device,
            verbose=False,
        )
        phases = torch.rand(8, model.n_phases, dtype=dtype, device=device) * 2 * torch.pi
        U = model.U_from_phases(phases)
        assert U.shape == (8, n_modes, n_modes)
        assert U.dtype == model.cdtype


class TestDecomposition:
    """Tests for unitary decomposition (phases_from_U)."""

    @pytest.mark.parametrize("n_modes", [6, 8, 12, 20, 24, 32, 48])
    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_phases_from_U_single(self, n_modes: int, arch_cls, dtype: torch.dtype, device: torch.device):
        """Test decomposition of single unitary matrix."""
        model = arch_cls(
            n_modes=n_modes,
            non_linear=True,
            unbalanced_beam_splitters=True,
            dtype=dtype,
            device=device,
            verbose=False,
        )
        U_target = get_haar_unitary(n_modes, batch_size=1, dtype=dtype, device=device)
        U_target = U_target.squeeze(0)
        phases = model.phases_from_U(U_target)
        assert phases.shape == (model.n_phases,)

    @pytest.mark.parametrize("n_modes", [6, 8, 12, 20, 24, 32, 48])
    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_phases_from_U_batch(self, n_modes: int, arch_cls, dtype: torch.dtype, device: torch.device):
        """Test decomposition of batch of unitary matrices."""
        model = arch_cls(
            n_modes=n_modes,
            non_linear=True,
            unbalanced_beam_splitters=True,
            dtype=dtype,
            device=device,
            verbose=False,
        )
        batch_size = 32
        U_target = get_haar_unitary(n_modes, batch_size=batch_size, dtype=dtype, device=device)
        phases = model.phases_from_U(U_target)
        assert phases.shape == (batch_size, model.n_phases)

    @pytest.mark.parametrize("n_modes", [6, 8, 12, 20, 24, 32, 48])
    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_decomposition_fidelity(self, n_modes: int, arch_cls, dtype: torch.dtype, device: torch.device):
        """Test that decomposition produces correct unitaries (high fidelity)."""
        model = arch_cls(
            n_modes=n_modes,
            non_linear=True,
            unbalanced_beam_splitters=True,
            dtype=dtype,
            device=device,
            verbose=False,
        )

        batch_size = 64
        U_target = get_haar_unitary(n_modes, batch_size=batch_size, dtype=dtype, device=device)
        U_target_real, _, _ = make_real_border(U_target)

        # forward
        phases = model.phases_from_U(U_target_real)
        currents = model.currents_from_phases(phases)

        # backward
        phases_exp = model.phases_from_currents(currents)
        U_exp = model.U_from_phases(phases_exp)
        U_exp, *_ = make_real_border(U_exp)

        # fidelity
        fids = fidelity(U_target_real, U_exp)
        amp_fids = amplitude_fidelity(U_target_real, U_exp)

        # Check mean fidelity is high
        assert fids.mean() > 0.999, f"Mean fidelity {fids.mean():.6f} too low for N={n_modes}"
        assert amp_fids.mean() > 0.999, f"Mean amp fidelity {amp_fids.mean():.6f} too low for N={n_modes}"

        # Check minimum fidelity is reasonable
        assert fids.min() > 0.99, f"Min fidelity {fids.min():.6f} too low for N={n_modes}"


class TestCurrentFromPhases:
    """Tests for current from phases inversion."""

    @pytest.mark.parametrize("n_modes", [6, 8, 12, 20, 24, 32, 48])
    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_currents_from_phases_roundtrip(self, n_modes: int, arch_cls, dtype: torch.dtype, device: torch.device):
        """Test phases -> currents -> phases roundtrip."""
        model = arch_cls(
            n_modes=n_modes,
            non_linear=True,
            unbalanced_beam_splitters=True,
            dtype=dtype,
            device=device,
            verbose=False,
        )
        phases_orig = torch.rand(16, model.n_phases, dtype=dtype, device=device) * 2 * torch.pi
        currents = model.currents_from_phases(phases_orig)
        phases_recon = model.phases_from_currents(currents)

        # Phases should match modulo 2π for the used phases only
        used_mask = model.static_phases_mask
        diff = torch.remainder(phases_recon[:, used_mask] - phases_orig[:, used_mask], 2 * torch.pi)
        diff = torch.minimum(diff, 2 * torch.pi - diff)
        assert diff.max() < 1e-4, f"Phase roundtrip error too large: {diff.max():.6f}"

    @pytest.mark.parametrize("n_modes", [6, 8, 12, 20, 24, 32, 48])
    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_currents_from_phases_positive(self, n_modes: int, arch_cls, dtype: torch.dtype, device: torch.device):
        """Test that computed currents are non-negative."""
        model = arch_cls(
            n_modes=n_modes,
            non_linear=True,
            unbalanced_beam_splitters=True,
            dtype=dtype,
            device=device,
            verbose=False,
        )
        phases = torch.rand(32, model.n_phases, dtype=dtype, device=device) * 2 * torch.pi
        currents = model.currents_from_phases(phases)
        assert (currents >= 0).all(), "Currents should be non-negative"


class TestCalibrationExportLoad:
    """Tests for calibration export and loading."""

    @pytest.mark.parametrize("n_modes", [6, 8, 12, 20, 24, 32, 48])
    @pytest.mark.parametrize("arch_cls", [Bell, Clements])
    def test_export_load_calibration(self, n_modes: int, arch_cls, dtype: torch.dtype, device: torch.device, tmp_path):
        """Test exporting and loading calibration preserves model state."""
        model = arch_cls(
            n_modes=n_modes,
            non_linear=True,
            unbalanced_beam_splitters=True,
            dtype=dtype,
            device=device,
            verbose=False,
        )
        # Modify parameters slightly
        with torch.no_grad():
            model.static_phases.add_(0.1)
            model.xtalk.add_(0.01 * torch.eye(model.n_phases, dtype=dtype, device=device))
            if model.non_linear:
                model.nl_factor.fill_(0.001)
            if model.unbalanced_beam_splitters:
                model.sigma.fill_(torch.pi / 4 + 0.01)

        cal_path = tmp_path / "test_calibration.pkl"
        model.export_calibration(cal_path)

        # Create new model and load
        model2 = arch_cls(
            n_modes=n_modes,
            non_linear=True,
            unbalanced_beam_splitters=True,
            dtype=dtype,
            device=device,
            verbose=False,
        )
        model2.load_calibration(cal_path)

        # Check parameters match (only for used/masked elements, since export applies masks)
        sp_mask = model.static_phases_mask
        xt_mask = model.xtalk_mask
        assert torch.allclose(model.static_phases[sp_mask], model2.static_phases[sp_mask], atol=1e-6)
        assert torch.allclose(model.xtalk[xt_mask], model2.xtalk[xt_mask], atol=1e-6)
        if model.non_linear:
            assert torch.allclose(model.nl_factor[sp_mask], model2.nl_factor[sp_mask], atol=1e-6)
        if model.unbalanced_beam_splitters:
            assert torch.allclose(model.sigma, model2.sigma, atol=1e-6)


class TestModelEquivalence:
    """Tests comparing Bell and Clements models."""

    @pytest.mark.parametrize("n_modes", [6, 8, 12])
    def test_same_architecture_produces_same_results(self, n_modes: int, dtype: torch.dtype, device: torch.device):
        """Two models of same architecture with same params should give same output."""
        model1 = Bell(
            n_modes=n_modes, non_linear=True, unbalanced_beam_splitters=True, dtype=dtype, device=device, verbose=False
        )
        model2 = Bell(
            n_modes=n_modes, non_linear=True, unbalanced_beam_splitters=True, dtype=dtype, device=device, verbose=False
        )

        # Copy params from model1 to model2
        model2.load_state_dict(model1.state_dict())

        currents = torch.rand(8, model1.n_phases, dtype=dtype, device=device) * 10
        U1 = model1(currents)
        U2 = model2(currents)

        assert torch.allclose(U1, U2, atol=1e-6)


class TestPropagation:
    """Propagation has a hand-written backward pass: check it against finite differences."""

    @pytest.mark.parametrize("arch", [Bell, Clements])
    @pytest.mark.parametrize("n_modes", [4, 6])
    def test_gradients(self, arch, n_modes):
        torch.manual_seed(0)
        model = arch(n_modes, unbalanced_beam_splitters=True, dtype=torch.float64, device="cpu", verbose=False)
        phases = (6 * torch.rand(2, model.n_phases, dtype=torch.float64)).requires_grad_()
        sigma = (torch.pi / 4 + 0.1 * torch.randn_like(model.sigma)).detach().requires_grad_()

        def power(phases, sigma):
            model._parameters["sigma"] = sigma
            return model._propagate(phases).abs() ** 2

        assert torch.autograd.gradcheck(power, (phases, sigma))

    @pytest.mark.parametrize("arch", [Bell, Clements])
    def test_same_light_without_gradients(self, arch):
        model = arch(6, dtype=torch.float64, device="cpu", verbose=False)
        currents = 10 * torch.rand(3, model.n_phases, dtype=torch.float64)
        with torch.no_grad():
            expected = model(currents)
        assert torch.equal(model(currents), expected)


@pytest.mark.parametrize("arch", [Bell, Clements])
@pytest.mark.parametrize("nl_ampl", ["positive", "negative", "mixed", "some zeros"])
def test_currents_undo_the_non_linear_factors(arch, nl_ampl):
    """Whatever their sign. The non-linear part used to be ignored for all the heaters if one factor was zero."""
    model = arch(6, non_linear=True, verbose=False, dtype=torch.float64)
    used = model.static_phases_mask
    factor = torch.linspace(-1, 1, model.n_phases, dtype=torch.float64)
    factor = {
        "positive": 5 * factor.abs(),
        "negative": -factor.abs(),
        "mixed": factor,
        "some zeros": factor.clamp(min=0),
    }
    with torch.no_grad():
        model.nl_factor.copy_(factor[nl_ampl] * 1e-3 * used)  # up to 10% at 10 mA
    phases = 2 * torch.pi * torch.rand(20, model.n_phases, dtype=torch.float64)
    error = model.phases_from_currents(model.currents_from_phases(phases)) - phases
    error = torch.remainder(error + torch.pi, 2 * torch.pi) - torch.pi
    assert error[:, used].abs().max() < 1e-9


class TestCrosstalkMatrix:
    """The cross-talk matrix comes from the heat on the waveguides, for any number of modes."""

    @pytest.mark.parametrize("n_modes", [2, 4, 6, 8, 12])
    @pytest.mark.parametrize("arch", [Bell, Clements])
    def test_light_paths_are_exact(self, arch, n_modes):
        """Random phases on every waveguide of every layer give the same light as the phases that they add up to."""
        model = arch(n_modes, unbalanced_beam_splitters=True, dtype=torch.float64, device="cpu", verbose=False)
        with torch.no_grad():
            model.sigma.add_(0.1 * torch.randn_like(model.sigma))
            upper, lower = model.light_paths(n_modes)[2]
            layers = torch.arange(upper.shape[1])
            errors = 2 * torch.pi * torch.rand(len(layers), n_modes, dtype=torch.float64)
            if arch is Clements and n_modes > 2:
                errors[2] = 0  # only the phase shifters that are not used could heat this layer
            light = Propagation.apply(errors.unsqueeze(2), model._mixing_layers()).permute(1, 0, 2)
            phases = (errors[layers, upper] - errors[layers, lower]).sum(1)
            torch.testing.assert_close(model._propagate(phases.unsqueeze(0)).abs(), light.abs())
        assert (phases[~model.static_phases_mask] == 0).all()

    @pytest.mark.parametrize("n_modes", [2, 4, 6, 12, 24])
    @pytest.mark.parametrize("arch", [Bell, Clements])
    def test_signs_and_layout(self, arch, n_modes, dtype):
        xtalk, sign = arch.compute_crosstalk_matrix(n_modes, dtype=dtype), arch._xtalk_sign(n_modes, dtype)
        assert xtalk.dtype == dtype
        assert (xtalk[sign == 0] == 0).all()
        assert (xtalk * sign >= 0).all()
        assert (xtalk.diagonal()[sign.diagonal() != 0] > 0).all()

    @pytest.mark.parametrize(
        "arch, n_modes, n_free", [(Bell, 6, 8), (Bell, 12, 50), (Clements, 6, 24), (Clements, 12, 355)]
    )
    def test_free_signs(self, arch, n_modes, n_free, dtype):
        """Heaters at the same distance from both arms: no net heat, whatever the profile."""
        model = arch(n_modes, dtype=dtype, verbose=False)
        assert len(model.xtalk_sign_free) == n_free
        other = arch.compute_crosstalk_matrix(n_modes, 0.013, 0.415, 0.4, dtype=dtype)
        no_net_heat = model.xtalk_mask & (other.to(model.device) == 0)
        assert torch.equal(model.xtalk_sign_free, no_net_heat.flatten().nonzero().squeeze(1))

    def test_defaults_agree_with_the_measured_chips(self):
        """Mean coefficients of the two 6 mode chromium chips."""
        clements = Clements.compute_crosstalk_matrix(6)[:3, :3]  # phase shifters on waveguides 0, 2 and 4
        measured = {(0, 0): 0.0741, (0, 1): -0.0104, (1, 0): 0.0030, (0, 2): -0.0022, (2, 0): 0.0011}
        for entry, value in measured.items():
            assert clements[entry].item() == pytest.approx(value, rel=0.25)
        bell = Bell.compute_crosstalk_matrix(6)[5:10, 5:10]  # second column
        measured = {(0, 0): 0.0890, (4, 4): 0.0739, (1, 2): 0.0139, (1, 3): 0.0003, (0, 4): -0.0154, (4, 0): 0.0013}
        for entry, value in measured.items():
            assert bell[entry].item() == pytest.approx(value, rel=0.25, abs=0.001)

    @pytest.mark.parametrize("arch", [Bell, Clements])
    def test_currents_stay_low_in_large_meshes(self, arch, dtype):
        """The heat adds up along the light path, but no phase needs much more than the current of a 2pi shift."""
        model = arch(32, dtype=dtype, device="cpu", verbose=False)
        currents = model.currents_from_phases(2 * torch.pi * torch.rand(4, model.n_phases, dtype=dtype))
        assert currents.max() < 1.2 * (2 * torch.pi / (0.093 * (1 - 0.22))) ** 0.5

    @pytest.mark.parametrize("arch", [Bell, Clements])
    def test_custom_values(self, arch):
        default = arch.compute_crosstalk_matrix(8)
        torch.testing.assert_close(arch.compute_crosstalk_matrix(8, xtalk_ampl=0.186), 2 * default)
        steep = arch.compute_crosstalk_matrix(8, falloff=3.0)
        far = default.abs() < 0.1 * default.max()
        assert steep[far].abs().sum() < 0.5 * default[far].abs().sum()
        scatter = torch.ones(56, 8, dtype=torch.float64)
        scatter[40] = 1.5  # one phase shifter with a higher resistance: only its column changes
        ratio = arch.compute_crosstalk_matrix(8, scatter=scatter).abs().sum(0) / default.abs().sum(0)
        assert ratio[40].item() == pytest.approx(1.5)
        assert ratio[[39, 41]].tolist() == pytest.approx([1, 1])


def _redundant(n_modes: int, **settings) -> Bell:
    """Bell chip with a heater on every waveguide, and random parameters."""
    chip = {"non_linear": True, "unbalanced_beam_splitters": True, "redundant": True}
    model = Bell(n_modes, dtype=torch.float64, device="cpu", verbose=False, **{**chip, **settings})
    model.load_state_dict(dict(zip(("static_phases", "xtalk", "nl_factor", "sigma"), generate_random_calibration(model))), False)
    return model


class TestRedundant:
    """Bell chips with a heater on every waveguide of every column, all with a current."""

    @pytest.mark.parametrize("n_modes", [2, 4, 6, 12, 20])
    def test_same_light_as_the_heat_on_every_waveguide(self, n_modes):
        """The heat of all the heaters, put directly on the waveguides, gives the light that the model predicts."""
        model = Bell(n_modes, dtype=torch.float64, device="cpu", verbose=False, redundant=True)
        assert model.n_phases == n_modes**2 and model.n_used_phases == (n_modes - 1) ** 2
        currents = 10 * torch.rand(5, n_modes**2, dtype=torch.float64)
        distance = (torch.arange(n_modes).unsqueeze(1) - torch.arange(n_modes)).abs()
        heat = 0.093 * torch.where(distance == 0, 1.0, 0.22 / distance.clamp(min=1).double())
        on_waveguides = (currents**2).view(5, n_modes, n_modes) @ heat  # (B, column, waveguide)
        with torch.no_grad():
            light = Propagation.apply(on_waveguides.permute(1, 2, 0), model._mixing_layers()).permute(1, 0, 2)
            torch.testing.assert_close(model(currents), light.abs())

    @pytest.mark.parametrize("n_modes", [2, 6, 12])
    def test_signs(self, n_modes):
        xtalk, sign = Bell.compute_crosstalk_matrix(n_modes, redundant=True), Bell._xtalk_sign(n_modes, redundant=True)
        assert (xtalk[sign == 0] == 0).all() and (xtalk * sign >= 0).all()

    def test_same_as_before_when_the_added_heaters_are_off(self):
        n_modes, plain = 6, Bell(6, dtype=torch.float64, device="cpu", verbose=False)
        model = Bell(6, dtype=torch.float64, device="cpu", verbose=False, redundant=True)
        currents = 10 * torch.rand(4, n_modes, n_modes, dtype=torch.float64)
        currents[..., -1] = 0
        currents[:, 0, 1::2] = currents[:, -1, ::2] = 0
        with torch.no_grad():
            torch.testing.assert_close(model(currents.flatten(1)), plain(currents[..., :-1].flatten(1)))

    def test_gradients_only_where_there_is_something(self):
        model = _redundant(6)
        (model(10 * torch.rand(50, 36, dtype=torch.float64)) ** 4).sum().backward()
        assert torch.equal(model.static_phases.grad != 0, model.static_phases_mask)
        assert torch.equal(model.xtalk.grad != 0, model.xtalk_mask)
        assert (model.nl_factor.grad != 0).all()  # every heater has its own
        n_heaters, n_phases, n_mzis = 36, 25, 15
        assert model.training_parameters == n_phases + n_heaters + n_mzis + int(model.xtalk_mask.sum())

    def test_from_a_matrix_to_the_currents(self):
        """The heaters that the mesh does not need stay off."""
        model = _redundant(12, unbalanced_beam_splitters=False)
        target = get_haar_unitary(12, batch_size=8, dtype=torch.float64, device="cpu")
        phases = model.phases_from_U(target)
        currents = model.currents_from_phases(phases)
        assert phases.shape == currents.shape == (8, 144)
        assert (currents[:, ~model.static_phases_mask] == 0).all()
        assert amplitude_fidelity(target, model(currents)).min() > 1 - 1e-9

    def test_calibration_file(self, tmp_path):
        model = _redundant(6)
        model.export_calibration(tmp_path / "chip.pkl")
        settings = {"non_linear": True, "unbalanced_beam_splitters": True, "verbose": False, "device": "cpu"}
        other = Bell(6, str(tmp_path / "chip.pkl"), redundant=True, **settings)
        currents = 10 * torch.rand(4, 36, dtype=torch.float64)
        torch.testing.assert_close(other(currents), model(currents))
        with pytest.raises(ValueError, match="mismatch"):
            Bell(6, str(tmp_path / "chip.pkl"), **settings)

    def test_not_for_clements(self):
        with pytest.raises(ValueError, match="only for Bell"):
            Clements(6, redundant=True, verbose=False)

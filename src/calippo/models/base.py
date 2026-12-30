"""
@author: Andrea Crespi, Francesco Ceccarelli, Riccardo Albiero

Base digital twin model for Universal Photonic Processors (UPP).

This module defines the abstract base class implementing the common interface,
parameter and calibration management, current-to-phase conversions, and batched
forward propagation shared across all UPP mesh architectures.

Classes
-------
Mesh
    Abstract base class defining the standard mesh for UPP digital twins.
"""

from __future__ import annotations

import pathlib
import pickle
from abc import ABC, abstractmethod
from functools import lru_cache

import torch

from calippo.models.decomposition import _COMPLEX_OF, ClementsDecompositionMixin
from calippo.tools import get_device, save_pickle
from calippo.train_logger import Log


class Propagation(torch.autograd.Function):
    """Light through a mesh: ``U = M[L] @ D[L - 1] @ M[L - 1] @ ... @ D[0] @ M[0]``, with ``D[l] = diag(exp(i * phases[l]))``.

    Takes ``phases`` of shape ``(L, N, B)`` and ``M`` of shape ``(L + 1, N, N)``, returns ``U`` of shape ``(N, B, N)``.

    Same result and gradients as autograd, but it keeps one array per layer instead of two and reuses the others: at
    large N most of the time goes in moving data in and out of the cache. The array it keeps is ``W[l] = i * D[l] @ U``,
    the derivative of the light with respect to the phases, so their gradient is a product of real numbers.
    """

    @staticmethod
    def forward(ctx, phases, M):
        L, N, B = phases.shape
        screens = torch.polar(torch.ones_like(phases), phases).unsqueeze(3)
        light, U = M[0].unsqueeze(1), screens.new_empty(N, B * N)
        # One tensor per layer: a single large one would get new memory from the system at every call. Without gradients
        # the same tensor serves all the layers.
        W = [torch.empty_like(U) for _ in range(L)] if any(ctx.needs_input_grad) else [torch.empty_like(U)] * L
        for W_l, i_screen, M_l in zip(W, 1j * screens, -1j * M[1:]):
            torch.mul(light, i_screen, out=W_l.view(N, B, N))
            light = torch.mm(M_l, W_l, out=U).view(N, B, N)
        ctx.save_for_backward(M, screens, *W)
        return light

    @staticmethod
    def backward(ctx, grad):
        M, screens, *W = ctx.saved_tensors
        L, N, B, _ = screens.shape
        grad = grad.reshape(N, B * N)
        grad_phases = screens.real.new_empty(L, N, B)
        grad_M = torch.empty_like(M) if ctx.needs_input_grad[1] else None
        M_H, conj_screens = M.mH.resolve_conj(), screens.conj().resolve_conj()
        before, after = torch.empty_like(grad), torch.empty_like(grad)  # gradients around each screen
        product = grad_phases.new_empty(N, B, 2 * N)
        for l in reversed(range(L)):
            if grad_M is not None:
                grad_M[l + 1] = 1j * torch.mm(grad, W[l].mH)
            torch.mm(M_H[l + 1], grad, out=after)
            torch.mul(torch.view_as_real(after).view(N, B, 2 * N), torch.view_as_real(W[l]).view(N, B, 2 * N), out=product)
            torch.sum(product, 2, out=grad_phases[l])
            grad = torch.mul(after.view(N, B, N), conj_screens[l], out=before.view(N, B, N)).view(N, B * N)
        if grad_M is not None:
            grad_M[0] = grad.view(N, B, N).sum(1)
        return grad_phases, grad_M


class Mesh(ClementsDecompositionMixin, torch.nn.Module, ABC):
    """
    Abstract base class for UPP meshes.
    It defines the common interface and internal structures that all mesh
    topologies must implement.

    Parameters
    ----------
    n_modes : int
        Number of optical modes (must be even in this version).
    calibration_file : str, optional
        Path to a pickle file containing the hardware calibration data.
        If None, an ideal calibration is initialized.
    non_linear : bool, optional
        If True, a non-linear relation between phases and currents is applied:
        phases = static_phases + xtalk @ (I^2 * (1 + nl_factor * I^2)).
        Default is False (purely quadratic relation).
    unbalanced_beam_splitters : bool, optional
        If True, the beam splitters are treated as unbalanced and the splitting ratio is learnt during training.
        Default is False, all beam splitters are set to 50:50.
    device : str or torch.device, optional
        Device on which parameters and buffers are stored. If None (default),
        CUDA is used when available, otherwise the CPU.
    dtype : str or torch.dtype, optional
        Real floating-point type of parameters, phases and currents: ``torch.float32``
        or ``torch.float64`` (default). Unitaries and mixing layers use the matching
        complex type (``complex64`` or ``complex128``), available as ``self.cdtype``.
    redundant : bool, optional
        If True, the chip has a heater on every waveguide of every layer, ``N^2``, and all of them can have a current
        (only Bell). The mesh does not need the ones that are added, so they have no phase, but their heat reaches the
        phases of the others. Default is False: ``N(N-1)`` heaters, and those that the mesh does not need are off.
    """

    def __init__(
        self,
        n_modes: int,
        calibration_file: str | None = None,
        non_linear: bool = False,
        unbalanced_beam_splitters: bool = False,
        device: str | torch.device | None = None,
        dtype: str | torch.dtype = torch.float64,
        verbose: bool = True,
        redundant: bool = False,
    ) -> None:
        super().__init__()

        if n_modes % 2 != 0:
            n_modes -= 1
            Log.error(f"Modes must be EVEN for this version. We shall take {n_modes} modes.")

        self.n_modes = n_modes  # Number of modes
        self.redundant = redundant  # Heater on every waveguide flag
        self.n_phases = n_modes * (n_modes if redundant else n_modes - 1)  # Number of heaters, one current each
        self.n_mzis = n_modes * (n_modes - 1) // 2  # Number of interferometers
        self.n_used_phases = (n_modes - 1) ** 2  # Number of in-use tunable parameters
        self.non_linear = non_linear  # Thermal phase shifters non-linear flag
        self.unbalanced_beam_splitters = unbalanced_beam_splitters  # Unbalanced beam splitters flag

        # Numerical precision: real dtype and matching complex dtype
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        if dtype not in _COMPLEX_OF:
            raise ValueError(f"dtype must be torch.float32 or torch.float64, found {dtype}.")
        self.dtype = dtype
        self.cdtype = _COMPLEX_OF[dtype]

        # Signs of the cross-talk, and which phases and coefficients exist in this layout (buffers, not trainable)
        xtalk_sign = self._xtalk_sign(self.n_modes, dtype=self.dtype, redundant=redundant)
        self.register_buffer("xtalk_sign", xtalk_sign, persistent=False)
        self.register_buffer("static_phases_mask", xtalk_sign.diagonal() != 0)
        self.register_buffer("xtalk_mask", xtalk_sign != 0)
        # Heaters that change some phase. The same as static_phases_mask, unless the chip is redundant
        self.register_buffer("heater_mask", self.xtalk_mask.any(0), persistent=False)
        # A heater as far from one arm as from the other gives no net heat: small differences decide the sign, not the
        # layout. Positions of these coefficients in the flattened matrix
        ideal_xtalk = self.compute_crosstalk_matrix(self.n_modes, dtype=self.dtype, redundant=redundant)
        ideal_xtalk = ideal_xtalk * self.xtalk_mask
        sign_free = (self.xtalk_mask & (ideal_xtalk == 0)).flatten().nonzero().squeeze(1)
        self.register_buffer("xtalk_sign_free", sign_free, persistent=False)
        self._build_lookup_tables()

        if calibration_file is not None:
            static_phases, xtalk, nl_factor, sigma = self.read_calibration(calibration_file)
        else:
            static_phases, nl_factor = torch.zeros(2, self.n_phases, dtype=self.dtype).unbind()
            xtalk = ideal_xtalk
            sigma = torch.full((self.n_mzis,), torch.pi / 4, dtype=self.dtype)
        self.static_phases = torch.nn.Parameter(static_phases.clone())
        self.xtalk = torch.nn.Parameter(xtalk)
        self.nl_factor = torch.nn.Parameter(nl_factor.clone())
        self.sigma = torch.nn.Parameter(sigma)

        self.to(get_device(device))  # parameters and every registered buffer (masks, lookup tables)

        if verbose:
            Log.model_summary(
                architecture=self.architecture,
                n_modes=self.n_modes,
                n_phases=self.n_phases,
                n_used=self.n_used_phases,
                non_linear=self.non_linear,
                unbalanced_beam_splitters=self.unbalanced_beam_splitters,
                device=self.device,
                dtype=self.dtype,
                xtalk_nz=int(self.xtalk_mask.sum().item()),
                n_heaters=int(self.heater_mask.sum().item()),
            )

    @property
    def training_parameters(self) -> int:
        """Number of trainable numbers: used static phases and cross-talk coefficients, plus non-linear factors and beam
        splitters when the model has them."""
        n_static, n_xtalk = int(self.static_phases_mask.sum()), int(self.xtalk_mask.sum())
        n_nl = int(self.heater_mask.sum()) if self.non_linear else 0
        n_sigma = self.n_mzis if self.unbalanced_beam_splitters else 0
        return n_static + n_nl + n_xtalk + n_sigma

    @staticmethod
    @abstractmethod
    def _xtalk_sign(n_modes: int, dtype: torch.dtype, redundant: bool = False) -> torch.Tensor:
        """Generate the cross-talk sign matrix for the specific architecture.

        Parameters
        ----------
        n_modes : int
            Number of optical modes.
        dtype : torch.dtype
            Output data type.
        redundant : bool, optional
            Heater on every waveguide, see ``Mesh``.

        Returns
        -------
        torch.Tensor
            A tensor of shape ``(n_phases, n_phases)`` with entries in ``{-1, 0, +1}``.
        """
        pass

    @staticmethod
    @abstractmethod
    def light_paths(n_modes: int, redundant: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Where the light that sets each phase travels.

        A phase of the mesh is the difference between the two arms of an interferometer. Whatever changes the waveguides
        (heat, fabrication errors) enters it as ``value on the upper arm - value on the lower arm``, summed over the
        layers. This is exact: see ``TestCrosstalkMatrix`` in ``tests/test_models.py``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            - layer of each phase shifter, ``(n_phases,)``
            - waveguide of each phase shifter, ``(n_phases,)``
            - waveguides of the upper and lower arm of each phase in every layer, ``(2, n_phases, n_layers)``. They are
              the same waveguide where the phase does not depend on that layer.
        """

    @classmethod
    @lru_cache(maxsize=4)  # needed at every step while the training keeps the cross-talk structured
    def _heated_arms(cls, n_modes: int, redundant: bool, device: torch.device | None) -> tuple[torch.Tensor, ...]:
        """Distance of each phase shifter from each waveguide, ``(n_phases, n_modes)``. Then, for each cross-talk
        coefficient, its flat position in the matrix, and those of the two arms of the victim in the distances."""
        layer, mode, paths = cls.light_paths(n_modes, redundant)
        upper, lower = paths[:, :, layer]  # arms of each victim in the layer of each aggressor
        interacts = upper != lower
        if not redundant:  # the heaters that the mesh does not need are off
            interacts = interacts & interacts.diagonal()
        victim, aggressor = interacts.nonzero(as_tuple=True)
        distance = (torch.arange(n_modes) - mode.unsqueeze(1)).abs()
        position = victim * len(mode) + aggressor
        arms = (aggressor * n_modes + arm[victim, aggressor] for arm in (upper, lower))
        return tuple(x.to(device) for x in (distance, position, *arms))

    @classmethod
    def compute_crosstalk_matrix(
        cls,
        n_modes: int,
        xtalk_ampl: float = 0.093,
        decay: float = 0.22,
        falloff: float = 1.0,
        scatter: torch.Tensor | None = None,
        dtype: torch.dtype = torch.float64,
        device: torch.device | None = None,
        redundant: bool = False,
    ) -> torch.Tensor:
        """Plausible cross-talk matrix for any number of modes, from the heat that each phase shifter gives to the
        waveguides of its layer.

        The heat is ``xtalk_ampl`` on the heated waveguide and ``xtalk_ampl * decay / d ** falloff`` on the one ``d``
        waveguides away. A coefficient is the difference between the heat on the two arms of the victim
        (``light_paths``): a phase shifter gives ``xtalk_ampl * (1 - decay)`` between two neighbouring waveguides, and
        the other coefficients fall about as ``1 / d^2``. The signs agree with ``_xtalk_sign``.

        The defaults are the values measured on two chromium chips with 6 modes, one Bell and one Clements. The profile
        was measured up to 7 waveguides away: beyond that it is extrapolated.

        Parameters
        ----------
        n_modes : int
            Number of optical modes.
        xtalk_ampl : float, optional
            Phase per squared current on the heated waveguide (rad/mA2). Default 0.093.
        decay : float, optional
            Fraction of that heat on the nearest waveguides. Default 0.22.
        falloff : float, optional
            Exponent of the decrease with the distance beyond the nearest waveguides. Default 1.
        scatter : torch.Tensor, optional
            Factors ``(n_phases, n_modes)`` that multiply the heat of each phase shifter on each waveguide.
        redundant : bool, optional
            Heater on every waveguide, see ``Mesh``.

        Returns
        -------
        torch.Tensor
            Cross-talk matrix ``(n_phases, n_phases)`` in rad/mA2: rows are victims, columns are aggressors.
        """
        distance, position, upper, lower = cls._heated_arms(n_modes, redundant, device)
        heat = xtalk_ampl * torch.where(distance == 0, 1.0, decay / distance.clamp(min=1).to(dtype) ** falloff)
        if scatter is not None:
            heat = heat * scatter
        heat, n_phases = heat.flatten(), len(distance)
        xtalk = heat.new_zeros(n_phases * n_phases).scatter(0, position, heat[upper] - heat[lower])
        return xtalk.view(n_phases, n_phases)

    @property
    def device(self) -> torch.device:
        """Device on which the mesh parameters and buffers currently live."""
        return self.static_phases_mask.device

    @property
    @abstractmethod
    def architecture(self) -> str:
        """Architecture name (e.g., 'bell', 'clements')."""
        pass

    @abstractmethod
    def _layer_phases(self, phases: torch.Tensor) -> torch.Tensor:
        """Phases ``(B, n_phases)`` placed on the waveguides of each phase screen: ``(n_screens, n_modes, B)``."""

    @abstractmethod
    def _mixing_layers(self) -> torch.Tensor:
        """Beam splitters before, between and after the phase screens, from ``sigma``: ``(n_screens + 1, N, N)``."""

    def _propagate(self, phases: torch.Tensor) -> torch.Tensor:
        """Complex matrix ``(B, N, N)`` for each row of ``phases`` ``(B, n_phases)``."""
        return Propagation.apply(self._layer_phases(phases), self._mixing_layers()).permute(1, 0, 2)

    def _build_lookup_tables(self) -> None:
        """Constant buffers for ``_column_couplers``: the fixed entries of the ``N`` columns of beam splitters, and the
        flat position of the entries that depend on ``sigma``. Not saved in ``state_dict``."""
        N = self.n_modes
        half_N = N // 2

        pair_pat = torch.cat([torch.zeros(half_N, dtype=torch.long), torch.ones(half_N - 1, dtype=torch.long)])
        pair_row = torch.cat([torch.arange(0, N, 2), torch.arange(1, N - 1, 2)])
        pat = (torch.arange(half_N).unsqueeze(1) * 2 + pair_pat).reshape(-1)
        row = pair_row.repeat(half_N)

        def flat(row: torch.Tensor, col: torch.Tensor) -> torch.Tensor:
            return (pat * N + row) * N + col

        mix_index = torch.cat([flat(row, row), flat(row + 1, row + 1), flat(row, row + 1), flat(row + 1, row)])
        mix_const = torch.zeros(N, N, N, dtype=self.cdtype)
        mix_const[1::2, 0, 0] = 1.0  # odd patterns leave the two edge modes untouched
        mix_const[1::2, N - 1, N - 1] = 1.0

        self.register_buffer("_mix_index", mix_index, persistent=False)
        self.register_buffer("_mix_const", mix_const.reshape(-1), persistent=False)

    def _column_couplers(self) -> torch.Tensor:
        """The ``N`` columns of beam splitters, ``(N, N, N)``."""
        sigma = self.sigma if self.unbalanced_beam_splitters else self.sigma.detach()
        c, s = torch.cos(sigma), torch.sin(sigma)
        diag, off = torch.complex(c, torch.zeros_like(c)), torch.complex(torch.zeros_like(s), s)
        values = torch.cat([diag, diag, off, off])
        return self._mix_const.index_copy(0, self._mix_index, values).view(self.n_modes, self.n_modes, self.n_modes)

    def read_calibration(self, file_name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Read and extract calibration data from a pickle file.

        Parameters
        ----------
        file_name : str
            Path to the pickle file of the calibration.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            - static_phases (rad)
            - xtalk matrix (rad/mA2)
            - non_linear factor (rad/mA4)
            - MZI splitting ratio angle (rad)

        Raises
        ------
        ValueError
            If the number of modes or phases in the calibration file
            does not match the processor architecture.
        """

        # Load calibration file
        try:
            with open(file_name, "rb") as f:
                calibration = pickle.load(f)
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Calibration file not found: {file_name}") from e
        except (pickle.UnpicklingError, EOFError, ValueError, KeyError, IndexError) as pickle_err:
            try:
                calibration = torch.load(file_name, map_location=self.device, weights_only=False)
            except Exception as torch_err:
                raise ValueError(
                    f"Failed to load calibration file {file_name} with pickle ({pickle_err}) " f"or torch ({torch_err})"
                ) from torch_err

        # Input validation
        self._validate_calibration(calibration=calibration)

        dtype = self.dtype
        device = self.device

        # Get static phases vector
        static_phases = torch.as_tensor(calibration["static_phases"], dtype=dtype, device=device)
        static_phases = torch.remainder(static_phases, 2 * torch.pi)
        static_phases *= self.static_phases_mask.to(dtype)

        # Get cross-talk matrix
        xtalk = torch.as_tensor(calibration["xt_matrix"], dtype=dtype, device=device)
        xtalk *= self.xtalk_mask.to(dtype)

        # Get nl_factor
        if self.non_linear:
            nl_factor = torch.as_tensor(calibration["nl_factor"], dtype=dtype, device=device)
            nl_factor *= self.heater_mask.to(dtype)
        else:
            nl_factor = torch.zeros(self.n_phases, dtype=dtype, device=device)

        if self.unbalanced_beam_splitters:
            sigma = torch.as_tensor(calibration["sigma"], dtype=dtype, device=device)
        else:
            sigma = torch.pi / 4 * torch.ones(self.n_mzis, dtype=dtype, device=device)

        return static_phases, xtalk, nl_factor, sigma

    def _validate_calibration(self, calibration: dict) -> None:
        """Validate calibration dictionary structure and size."""

        required_keys = ["N", "n_heaters", "static_phases", "xt_matrix"]
        missing_keys = [k for k in required_keys if k not in calibration]

        if missing_keys:
            raise KeyError(f"Calibration file missing required keys: {missing_keys}. " f"Expected: {required_keys}")

        if calibration["N"] != self.n_modes:
            raise ValueError(f"Calibration modes mismatch: expected {self.n_modes}, " f"found {calibration['N']}")

        if calibration["n_heaters"] != self.n_phases:
            raise ValueError(
                f"Calibration phases mismatch: expected {self.n_phases}, " f"found {calibration['n_heaters']}"
            )

        if self.non_linear and "nl_factor" not in calibration:
            raise KeyError("Non-linear model is enabled, but 'nl_factor' not found in calibration file.")
        if self.unbalanced_beam_splitters and "sigma" not in calibration:
            raise KeyError("Unbalanced beam splitter model is enabled, but 'sigma' not found in calibration file.")

    def phases_from_currents(self, currents: torch.Tensor) -> torch.Tensor:
        """
        Calculate the optical phases for currents based on the cross-talk
        coefficients and non-linear factors. Supports batches (B, n_phases)
        or single (n_phases,).

        Parameters
        ----------
        currents : torch.Tensor
            Tensor of currents in mA.

        Returns
        -------
        torch.Tensor
            Tensor of calculated phases in rad.

        Raises
        ------
        ValueError
            If the last dimension of the input array does not match the
            expected number of phases for the mesh.
        """
        # Input validation
        if currents.shape[-1] != self.n_phases:
            raise ValueError(
                f"Dimension mismatch: expected last dimension to be {self.n_phases}, found {currents.shape[-1]}."
            )

        I2 = currents.to(device=self.device, dtype=self.dtype) ** 2
        I2_eff = I2 * (1 + self.nl_factor * I2)

        # Calculate phases (Gradient support): (B, P) @ (P, P).T -> (B, P)
        phases = self.static_phases + I2_eff @ self.xtalk.T
        return torch.remainder(phases, 2 * torch.pi)

    def _remap_external_phases(self, phases: torch.Tensor) -> torch.Tensor:
        """From the phases of the decomposition to those of the heaters. Nothing to do by default."""
        return phases

    def U_from_phases(self, phases: torch.Tensor) -> torch.Tensor:
        """
        Calculate the unitary matrix representation of the processor from the
        provided optical phases. Supports single ``(n_phases,)`` or batched
        ``(B, n_phases)`` inputs.

        Parameters
        ----------
        phases : torch.Tensor
            Tensor of optical phases in rad. Shape ``(n_phases,)`` or ``(B, n_phases)``.

        Returns
        -------
        torch.Tensor
            Complex unitary matrix resulting from propagation.
            Shape ``(n_modes, n_modes)`` or ``(B, n_modes, n_modes)``.

        Raises
        ------
        ValueError
            If the last dimension of ``phases`` does not match ``self.n_phases``.
        """
        if phases.shape[-1] != self.n_phases:
            raise ValueError(f"Dimension mismatch: expected {self.n_phases} elements, found {phases.shape[-1]}.")

        phases = phases.to(device=self.device, dtype=self.dtype)
        return self._propagate(self._remap_external_phases(phases)).contiguous()

    @staticmethod
    @torch.no_grad()
    def minimize_currents(target_diff, xtalk, max_iter=100, n_bisect=50, rtol=1e-3):
        """
        Bisection on the upper bound `num`: find the smallest num such that the
        solution of xtalk @ I2 = target (with 2*pi phase corrections) lies in [0, num].
        Returns the I2 solution for the best feasible num.
        """
        two_pi = 2 * torch.pi

        # xtalk is fixed, so invert once and reuse for every solve
        xtalk_inv = torch.linalg.inv(xtalk)

        I2_eff = xtalk_inv @ target_diff

        mean_I2 = I2_eff.mean()
        num_ok = float(mean_I2) ** 2
        num_ko = float(mean_I2 * 0.1) ** 2

        best_I2 = None
        for _ in range(n_bisect):
            num = (num_ok + num_ko) / 2
            target, I2 = target_diff, I2_eff

            for _ in range(max_iter):
                if not ((I2 < 0) | (I2 > num)).any():
                    break
                # +2pi where below 0, -2pi where above num
                target = target + two_pi * ((I2 < 0).to(target.dtype) - (I2 > num).to(target.dtype))
                I2 = xtalk_inv @ target

            feasible = bool(((I2 >= 0) & (I2 <= num)).all())
            if feasible:
                num_ok = num
                best_I2 = I2
            else:
                num_ko = num

            # num is already known to the required precision: further halvings change nothing in practice
            if best_I2 is not None and num_ok - num_ko <= rtol * num_ok:
                break

        if best_I2 is None:
            raise RuntimeError("No feasible solution found: increase num_ok or max_iter")

        return best_I2

    def currents_from_phases(self, phases: torch.Tensor) -> torch.Tensor:
        """
        Calculate the currents in mA required to achieve target optical phases,
        compensating for cross-talk and non-linear calibration.
        Supports single or batch processing. The heaters that the mesh does not need stay at 0.

        Parameters
        ----------
        phases : torch.Tensor
            Tensor of target phase values in rad. Shape (n_phases,) or (B, n_phases).

        Returns
        -------
        torch.Tensor
            Tensor of currents in mA. Shape (n_phases,) or (B, n_phases).

        Raises
        ------
        ValueError
            If the last dimension of the input array does not match the
            expected number of phases for the mesh.
        """

        # Input validation
        if phases.shape[-1] != self.n_phases:
            raise ValueError(
                f"Dimension mismatch: expected last dimension to be {self.n_phases}, found {phases.shape[-1]}."
            )

        dtype = self.dtype
        phases = torch.remainder(phases.to(self.device), 2 * torch.pi)

        # Reduce dimensions to used parameters in order to avoid singularities
        phases_used = phases[:, self.static_phases_mask]
        static_phases = self.static_phases[self.static_phases_mask].to(dtype)

        xtalk = self.xtalk[self.static_phases_mask][:, self.static_phases_mask].to(dtype)

        # Numerical inversion: xtalk @ I2_eff = target_diff, with phases wrapped to [0, 2*pi)
        target_diff = torch.remainder((phases_used - static_phases).T, 2 * torch.pi)
        I2_eff = self.minimize_currents(target_diff, xtalk).T

        # Closed-form inversion of I2_eff = I2 * (1 + nl_factor * I2), for factors of any sign (files of other
        # models can have negative ones) and also zero
        nl_factor = self.nl_factor[self.static_phases_mask].to(dtype)
        I2 = 2 * I2_eff / (1 + torch.sqrt((1 + 4 * nl_factor * I2_eff).clamp_min(0)))

        # Inherit the dtype directly from phases
        I = torch.zeros_like(phases)
        I[:, self.static_phases_mask] = torch.sqrt(I2)

        return I

    def forward(self, currents: torch.Tensor) -> torch.Tensor:
        """Training path: currents ``(B, n_phases)`` in mA to ``|U|``, in the physical basis of the heaters."""
        if currents.shape[-1] != self.n_phases:
            raise ValueError(
                f"Dimension mismatch: expected last dimension to be {self.n_phases}, found {currents.shape[-1]}."
            )
        I2 = currents.to(device=self.device, dtype=self.dtype) ** 2
        # The masks also stop the gradients of what does not exist in the chip
        if self.non_linear:
            I2 = I2 * (1 + (self.nl_factor * self.heater_mask) * I2)
        phases = torch.addmm(self.static_phases * self.static_phases_mask, I2, (self.xtalk * self.xtalk_mask).T)
        return torch.abs(self._propagate(phases)).contiguous()

    def export_calibration(
        self,
        path: str | pathlib.Path,
        state_dict: dict[str, torch.Tensor] | None = None,
    ) -> pathlib.Path:
        """Save the model's static phases, crosstalk matrix and nonlinear factor.

        Parameters
        ----------
        path : str or pathlib.Path
            Output file (parent folders are created).
        state_dict : dict, optional
            Weights to export instead of the model's current ones, e.g. the pipeline's
            ``best_weights``. Must contain ``static_phases``, ``xtalk`` and ``nl_factor``.

        Values are masked the same way ``Mesh.forward`` masks them, so the file holds the
        effective parameters. ``nl_factor`` is always written, which also lets a nonlinear
        model be rebuilt from the file.
        """
        source = state_dict if state_dict is not None else self.state_dict()

        dtype = self.dtype

        def param(name: str) -> torch.Tensor:
            return source[name].detach().to(dtype=dtype, device="cpu")

        static = param("static_phases")
        xtalk = param("xtalk")
        nl_factor = param("nl_factor")

        sp_mask = self.static_phases_mask.detach().to(dtype=dtype, device="cpu")
        xt_mask = self.xtalk_mask.detach().to(dtype=dtype, device="cpu")
        nl_mask = self.heater_mask.detach().to(dtype=dtype, device="cpu")

        calibration = {
            "N": int(self.n_modes),
            "n_heaters": int(self.n_phases),
            "static_phases": torch.remainder(static * sp_mask, 2 * torch.pi).numpy(),
            "xt_matrix": (xtalk * xt_mask).numpy(),
            "nl_factor": (nl_factor * nl_mask).numpy(),
            "sigma": param("sigma").numpy(),
        }

        path = save_pickle(path, calibration)
        Log.info(f"Calibration exported to {path}.")
        return path

    def load_calibration(self, path: str | pathlib.Path) -> None:
        """Load a calibration file into an existing model, in place.

        Reuses ``model.read_calibration``, so size checks and masking behave exactly as when
        passing ``calibration_file=`` to the constructor. For a linear model (``nonlinear=False``)
        the file's ``nl_factor`` is ignored and the model's is set to zero.
        """
        static_phases, xtalk, nl_factor, sigma = self.read_calibration(str(path))

        with torch.no_grad():
            for param, value in (
                (self.static_phases, static_phases),
                (self.xtalk, xtalk),
                (self.nl_factor, nl_factor),
                (self.sigma, sigma),
            ):
                param.copy_(value)  # copy_ converts device and dtype by itself
        Log.info(f"Calibration loaded from {path}")

"""
@author: Andrea Crespi, Francesco Ceccarelli, Riccardo Albiero

Digital twin models for Universal Photonic Processors (UPP).

This module defines objects implementing a photonic processor built
according to a sequence of mixing and phase layers. Multiple instances
are supported in parallel, namely multiple configurations of phases
can be calculated together using batch processing.

Classes
-------
Mesh
    Abstract base class defining the standard mesh for UPP digital twins.
Clements
    A photonic processor built according to Clements et al. Optica 3.12
    (2016): 1460-1465.
Bell
    A photonic processor built according to Bell et al. APL Photonics 6.7
    (2021).
"""

from __future__ import annotations

import dataclasses
import pathlib
import pickle
import time
from abc import ABC, abstractmethod

import matplotlib.pyplot as plt
import numpy as np
import scipy as sp
import torch

from calippo.tools import get_device


# Real dtype -> matching complex dtype
_COMPLEX_OF = {torch.float32: torch.complex64, torch.float64: torch.complex128}

class Mesh(torch.nn.Module, ABC):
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
        If None, a random calibration is generated.
    nonlinear : bool, optional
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
    """

    def __init__(
        self,
        n_modes: int,
        calibration_file: str | None = None,
        non_linear: bool = False,
        unbalanced_beam_splitters: bool = False,
        device: str | torch.device | None = None,
        dtype: str | torch.dtype = torch.float64,
    ) -> None:
        super().__init__()

        if n_modes % 2 != 0:
            n_modes -= 1
            print("Modes must be EVEN for this version.\n", f"We shall take {n_modes} modes.")

        self.n_modes = n_modes  # Number of modes
        self.n_phases = (n_modes - 1) * n_modes  # Number of tunable parameters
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
        
        # Register as PyTorch buffers for device compatibility (non-trainable)
        # TODO: make two properties for static_phases_mask adn xt_mask
        sp_mask, xt_mask = self._generate_masks()
        self.register_buffer("static_phases_mask", sp_mask)
        self.register_buffer("xtalk_mask", xt_mask)

        # Static (non-trainable) lookup structures used by the fast forward pass. They are non-persistent, so
        # state_dict() / checkpoints are exactly the same as before.
        self.register_buffer("phase_map", self._generate_phase_map(), persistent=False)
        self._build_mixing_structure()
        self._M_key = None  # cache key of the last mixing-layer build (see _refresh_mixing_layer)

        # Populates xtalk, static phases, nl_factor, and beam splitters angle
        if calibration_file is not None:
            sp, xt, nl, sigma = self.read_calibration(calibration_file)
        else:
            sp, xt, nl, sigma = self.generate_random_calibration(xtalk_ampl=1.0, static_phases_ampl=2 * torch.pi)

        # Register as torch.nn.Parameters to enable training
        self.static_phases = torch.nn.Parameter(sp)
        self.xtalk = torch.nn.Parameter(xt)
        self.nl_factor = torch.nn.Parameter(nl)
        self.sigma = torch.nn.Parameter(sigma)

        with torch.no_grad():
            self.register_buffer("M", self._compute_mixing_layer(), persistent=False)

        # Move all the parameters and buffers to the selected device
        self.to(get_device(device))  # moves parameters and every registered buffer (masks, M, lookup tables)

        # Output
        on = lambda flag: "Enabled" if flag else "Disabled"
        rows = [
            ("  Modes", self.n_modes),
            ("  Phases", f"{self.n_phases} tunable, {self.n_used_phases} used"),
            ("  Calibration", "none" or self.calibration_file),
            ("  Unbalanced BS", on(self.unbalanced_beam_splitters)),
            ("  Non-linear", on(self.non_linear)),
            ("  Device", f"{self.device}"),
            ("  Dtype", f"{self.dtype} / {self.cdtype}"),
        ]
        width = max(len(label) for label, _ in rows)
        print(" PROCESSOR MODEL SUMMARY ".center(40, "-"))
        for label, value in rows:
            print(f"{label:<{width}} : {value}")
        print()

    @property
    def device(self) -> torch.device:
        """Device on which the mesh parameters and buffers currently live."""
        return self.static_phases_mask.device

    @abstractmethod
    def _generate_masks(self) -> tuple[torch.Tensor, torch.Tensor]:
        pass

    @property
    @abstractmethod
    def n_mixing_layers(self) -> int:
        pass

    @abstractmethod
    def _compute_mixing_layer(self) -> torch.Tensor:
        pass

    def _generate_phase_map(self) -> torch.Tensor | None:
        """Constant (n_phases, n_phases) matrix R such that ``phases_eff = phases @ R.T`` applies the architecture's
        external-phase remapping. None (default) means no remapping is needed."""
        return None

    def _build_mixing_structure(self) -> None:
        """Hook: register any constant lookup buffers needed by ``_compute_mixing_layer`` / the forward pass."""

    def _forward_unitary(self, phases: torch.Tensor) -> torch.Tensor:
        """Unitary from phases that already went through ``phase_map``. Subclasses may override with a fast path."""
        return self.U_from_phases(phases)

    def _refresh_mixing_layer(self) -> None:
        """Bring ``self.M`` in sync with ``self.sigma`` for the forward pass, doing the work only when needed.

        - sigma is being trained (requires grad, grad mode on): rebuild every call, the autograd graph is required.
        - otherwise (sigma frozen, or evaluation under no_grad): rebuild only if sigma actually changed since the
          last build, detected through its in-place version counter / storage pointer.
        """
        sigma = self.sigma
        if sigma.requires_grad and torch.is_grad_enabled():
            self.M = self._compute_mixing_layer()
            self._M_key = None
            return
        key = (sigma._version, sigma.data_ptr(), sigma.device)
        if key != self._M_key:
            with torch.no_grad():
                self.M = self._compute_mixing_layer()
            self._M_key = key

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

        dtype= self.dtype
        device = self.device

        # Get static phases vector
        static_phases = torch.as_tensor(calibration["static_phases"], dtype=dtype, device=device)
        static_phases = torch.remainder(static_phases, 2 * torch.pi)
        static_phases *= self.static_phases_mask.to(dtype)  # type: ignore[operator]

        # Get cross-talk matrix
        xtalk = torch.as_tensor(calibration["xt_matrix"], dtype=dtype, device=device)
        xtalk *= self.xtalk_mask.to(dtype)  # type: ignore[operator]

        # Get nl_factor
        if self.non_linear:
            nl_factor = torch.as_tensor(calibration["nl_factor"], dtype=dtype, device=device)
            nl_factor *= self.static_phases_mask.to(dtype)  # type: ignore[operator]
        else:
            nl_factor = torch.zeros(self.n_phases, dtype=dtype, device=device)

        if self.unbalanced_beam_splitters:
            sigma = torch.as_tensor(calibration["sigma"], dtype=dtype, device=device)
        else:
            sigma = torch.pi / 4 * torch.ones(self.n_phases // 2, dtype=dtype, device=device)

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

    def generate_random_calibration(
        self,
        xtalk_ampl: float,
        static_phases_ampl: float,
        noise: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate a random calibration (static phases and cross-talk) for
        simulation purposes.

        Parameters
        ----------
        xtalk_ampl : float
            Average current-squared to phase gain (diagonal of the matrix) in rad/mA2.
        static_phases_ampl : float
            Amplitude for initial random static phase distribution in rad.
        noise : float, optional
            Noise amount on both diagonal and cross-talks. If None, defaults to xtalk_ampl/10.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            - static_phases (rad)
            - xtalk matrix (rad/mA2)
            - non_linear factor (rad/mA4)
            - MZI splitting ratio angle (rad)
        """

        # Set noise level
        if noise is None:
            noise = xtalk_ampl / 10.0

        device = self.device
        dtype = self.dtype
        
        # Build dataset
        sp_mask = torch.as_tensor(self.static_phases_mask, dtype=dtype)
        xt_mask = torch.as_tensor(self.xtalk_mask, dtype=dtype)

        # Generate static phases
        static_phases = (torch.rand(self.n_phases, device=device) * static_phases_ampl) % (2 * torch.pi)
        static_phases = static_phases * sp_mask

        # Generate cross-talk matrix
        xtalk = torch.eye(self.n_phases, device=device) * xtalk_ampl
        xtalk += (torch.rand(self.n_phases, self.n_phases, device=device) - 0.5) * noise
        xtalk = xtalk * xt_mask

        # Generate non-linear factor
        if self.non_linear:
            nl_factor = torch.full((self.n_phases,), noise / (2 * torch.pi), dtype=dtype, device=device)
            nl_factor = nl_factor * sp_mask
        else:
            nl_factor = torch.zeros(self.n_phases, dtype=dtype, device=device)

        # Generate MZI splitting ratio angle
        sigma = torch.pi / 4 * torch.ones(self.n_phases // 2, dtype=dtype, device=device)

        if self.unbalanced_beam_splitters:
            sigma += (
                0.0125 * torch.pi * (torch.rand(self.n_phases // 2, device=device) - 0.5)
            )  # BS as unbalanced as 45/55
            # sigma += 0.0250 * torch.pi * (torch.rand(self.n_phases // 2, device=device) - 0.5)  # BS as unbalanced as 40/60

        return static_phases, xtalk, nl_factor, sigma

    def generate_random_currents(self, current_ampl: float, batch_size: int | None = None) -> torch.Tensor:
        """
        Generate random currents in mA. Supports single vectors or batches.

        Parameters
        ----------
        current_ampl : float
            Maximum current amplitude in mA.
        batch_size : int, optional
            If provided, generates a batch of shape (batch_size, n_phases).

        Returns
        -------
        torch.Tensor
            Tensor of randomized currents in mA.
        """
        # Check dimension in order to provide always squeezed shape
        if batch_size is None:
            I = torch.sqrt(torch.rand(self.n_phases, device=self.device)) * current_ampl
        else:
            I = torch.sqrt(torch.rand(batch_size, self.n_phases, device=self.device)) * current_ampl

        # Return only useful currents
        return I.mul_(self.static_phases_mask.to(device=I.device, dtype=I.dtype))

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

    @abstractmethod
    def U_from_phases(self, phases: torch.Tensor) -> torch.Tensor:
        pass

    @staticmethod
    @torch.no_grad()
    def minimize_currents(target_diff, xtalk, max_iter=20, n_bisect=50, rtol=1e-3):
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
        Supports single or batch processing.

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
        phases_used = phases[:, self.static_phases_mask]  # type: ignore[operator]
        static_phases = self.static_phases[self.static_phases_mask].to(dtype)  # type: ignore[operator]

        used_rows = torch.any(self.xtalk_mask, dim=0)  # type: ignore[operator]
        xtalk = self.xtalk[used_rows][:, used_rows].to(dtype)

        # Numerical inversion: xtalk @ I2_eff = target_diff, with phases wrapped to [0, 2*pi)
        target_diff = torch.remainder((phases_used - static_phases).T, 2 * torch.pi)
        I2_eff = self.minimize_currents(target_diff, xtalk).T

        # Closed-form inversion of the non-linear relation assuming nl_factor > 0
        if self.non_linear:
            nl_factor = self.nl_factor[self.static_phases_mask].to(dtype)  # type: ignore[operator]
            I2 = (-1 + torch.sqrt(1 + 4 * nl_factor * I2_eff)) / (2 * nl_factor)
        else:
            I2 = I2_eff

        # Inherit the dtype directly from phases
        I = torch.zeros_like(phases)
        I[:, self.static_phases_mask] = torch.sqrt(I2)  # type: ignore[operator]

        return I

    @abstractmethod
    def phases_from_U(
        self,
        U_target: torch.Tensor,
        target_infidelity: float = 1e-6,
        **kwargs,
    ) -> torch.Tensor:
        pass

    def forward(self, currents):
        currents = currents.to(device=self.xtalk.device, dtype=self.xtalk.dtype)

        # Mask gradients to enforce physical parameters and prevent optimizer artifacts.
        sp_active = self.static_phases * self.static_phases_mask  # type: ignore[operator]
        xt_active = self.xtalk * self.xtalk_mask  # type: ignore[operator]

        I2 = currents**2
        if self.non_linear:
            I2 = I2 * (1 + (self.nl_factor * self.static_phases_mask) * I2)  # type: ignore[operator]
        if self.phase_map is not None:
            xt_active = self.phase_map @ xt_active
            sp_active = self.phase_map @ sp_active
        phases = torch.addmm(sp_active, I2.to(self.device), xt_active.T)

        # update the mixing layer matrix
        if self.unbalanced_beam_splitters:
            self._refresh_mixing_layer()

        U = torch.abs(self._forward_unitary(phases)).contiguous()
        return U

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
            return source[name].detach().to(dtype=dtype)

        static = param("static_phases")
        xtalk = param("xtalk")
        nl_factor = param("nl_factor")

        sp_mask = self.static_phases_mask.detach().to(dtype=dtype)
        xt_mask = self.xtalk_mask.detach().to(dtype=dtype)

        calibration = {
            "N": int(self.n_modes),
            "n_heaters": int(self.n_phases),
            "static_phases": torch.remainder(static * sp_mask, 2 * torch.pi).cpu().numpy(),
            "xt_matrix": (xtalk * xt_mask).cpu().numpy(),
            "nl_factor": (nl_factor * sp_mask.to(nl_factor.device)).cpu().numpy(),
            "sigma": param("sigma").cpu().numpy(),
        }

        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(calibration, f, protocol=pickle.HIGHEST_PROTOCOL)

        print(f"Calibration exported to {path}.")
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
            self.M = self._compute_mixing_layer()  # sigma may have changed
            self._M_key = None
        print(f"Calibration loaded from {path}")


@dataclasses.dataclass
class MZIOp:
    """
    One batched MZI operation

    Attributes
    ----------
    index : index of the MZI in the rectangular mesh (column-wise, MZI0 is the top-left one)
    m, n  : column indices of the 2×2 block  (m = n-1)
    theta : internal (splitting) phase, shape (B,)
    phi   : external phase, shape (B,)
    sigma    : splitting ratio of the beam splitters, shape (B,). Deafult is balanced operation, sigma = pi/4
    """

    index: int
    m: int
    n: int
    theta: torch.Tensor
    phi: torch.Tensor
    sigma: torch.Tensor = torch.tensor(torch.pi / 4)

    def __iter__(self):
        return iter((self.m, self.n, self.theta, self.phi, self.sigma))

    def __repr__(self):
        return f"MZI {self.index}"


class Clements(Mesh):
    """
    A photonic processor built according to the Clements rectangular mesh scheme
    (Clements et al., Optica 3.12, 2016: 1460-1465).

    Supports batched propagation and unitary decomposition with optional
    non-linear thermal phase shifters and unbalanced beam splitters.

    Parameters
    ----------
    n_modes : int
        Number of optical modes (must be even).
    calibration_file : str, optional
        Path to a pickle/torch file containing hardware calibration data.
        If None, a random calibration is generated.
    non_linear : bool, optional
        If True, models a quadratic-plus-quartic current-to-phase response.
        Default is False.
    unbalanced_beam_splitters : bool, optional
        If True, allows individual MZI beam-splitter angles ``sigma`` to differ
        from ``pi / 4`` and be learned during training. Default is False.
    device : str or torch.device, optional
        Compute device on which parameters and buffers are stored.
    dtype : str or torch.dtype, optional
        Real floating-point precision (``torch.float32`` or ``torch.float64``).
        Default is ``torch.float64``.
    """

    def __init__(
        self,
        n_modes: int,
        calibration_file: str | None = None,
        non_linear: bool = False,
        unbalanced_beam_splitters: bool = False,
        device: str | torch.device | None = None,
        dtype: str | torch.dtype = torch.float64,
    ) -> None:
        super().__init__(
            n_modes=n_modes,
            calibration_file=calibration_file,
            non_linear=non_linear,
            unbalanced_beam_splitters=unbalanced_beam_splitters,
            device=device,
            dtype=dtype,
        )

    def _generate_masks(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Generate the boolean masks for the Clements architecture, specifying
        which phases and cross-talk elements are physically implemented.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            A tuple containing ``(static_phases_mask, xtalk_mask)`` as boolean tensors.
        """
        N, P = self.n_modes, self.n_phases
        half_idx = P // 2

        static_phases_mask = torch.ones(P, dtype=torch.bool)
        static_phases_mask[half_idx : half_idx + N - 1] = False

        cols = torch.cat([torch.full((N // 2 - col % 2,), col, dtype=torch.long) for col in range(N)])
        modes = torch.cat([torch.arange(col % 2, N - 1, 2, dtype=torch.long) for col in range(N)])

        layer = torch.cat([2 * cols + 1, 2 * cols])
        mode = torch.cat([modes, modes])
        is_internal = torch.cat([
            torch.ones(half_idx, dtype=torch.bool),
            torch.zeros(half_idx, dtype=torch.bool),
        ])

        victim_layer, aggressor_layer = layer[:, None], layer[None, :]
        reach = (layer - 2 * (N - 1 - mode)).clamp(min=2)[:, None]

        internal_victim = is_internal[:, None] & is_internal[None, :] & (victim_layer == aggressor_layer)
        external_victim = (~is_internal[:, None]) & (reach <= aggressor_layer) & (aggressor_layer <= victim_layer)
        xtalk_mask = (internal_victim | external_victim) & static_phases_mask[:, None] & static_phases_mask[None, :]

        return static_phases_mask, xtalk_mask

    def _bs_tensor(self, sigma: torch.Tensor) -> torch.Tensor:
        """
        Generate the non-balanced beam-splitter matrices modelled with angle ``sigma``.

        BS(σ) = [[cos(σ), i*sin(σ)],
                 [i*sin(σ), cos(σ)]]

        Parameters
        ----------
        sigma : torch.Tensor
            BS angular parameters of shape ``(n_phases // 2,)``.

        Returns
        -------
        torch.Tensor
            2x2 BS complex matrices of shape ``(n_phases // 2, 2, 2)``.
        """
        c = torch.cos(sigma)
        s = torch.sin(sigma)
        zeros = torch.zeros_like(c)
        diag = torch.complex(c, zeros)
        off = torch.complex(zeros, s)
        return torch.stack([torch.stack([diag, off], dim=-1), torch.stack([off, diag], dim=-1)], dim=-2).to(
            self.cdtype
        )

    @property
    def n_mixing_layers(self) -> int:
        return 2 * self.n_modes  # Number of mixing layers (EXCLUDING the phase blocks)

    def _generate_phase_map(self) -> torch.Tensor:
        """
        Constant matrix ``R`` of shape ``(n_phases, n_phases)`` implementing the
        external-phase remapping of the Clements mesh:
        ``phases_eff = phases @ R.T``.
        """
        P, N = self.n_phases, self.n_modes
        R = torch.eye(P, dtype=self.dtype)
        offset = P // 2
        delta = int(N // 2 - 1)
        counter = 1
        for ii in range(N // 2 + offset, N - 1 + offset):
            for k in range(counter):
                R[ii + (k + 1) * delta] += R[ii]
            counter += 2
        return R

    def _build_mixing_structure(self) -> None:
        """
        Precompute constant lookup buffers used by ``_compute_mixing_layer`` and ``_propagate``:

        - ``_mix_const`` / ``_mix_index``: flattened representation of the ``N`` unique
          mixing-layer patterns and scatter indices for the beam-splitter entries.
        - ``_phase_pos``: flat ``(layer * N + mode)`` position of each phase in the
          stacked per-layer phase screens.
        """
        N, P = self.n_modes, self.n_phases
        half_N = N // 2
        n_layers = self.n_mixing_layers

        # ---- beam-splitter -> (pattern, row) placement
        pair_pat = torch.cat([torch.zeros(half_N, dtype=torch.long), torch.ones(half_N - 1, dtype=torch.long)])
        pair_row = torch.cat([torch.arange(0, N, 2, dtype=torch.long), torch.arange(1, N - 1, 2, dtype=torch.long)])

        pat = (torch.arange(half_N, dtype=torch.long).unsqueeze(1) * 2 + pair_pat.unsqueeze(0)).reshape(-1)
        r = pair_row.repeat(half_N)

        def flat(row: torch.Tensor, col: torch.Tensor) -> torch.Tensor:
            return (pat * N + row) * N + col

        mix_index = torch.cat([flat(r, r), flat(r + 1, r + 1), flat(r, r + 1), flat(r + 1, r)])
        mix_const = torch.zeros(N, N, N, dtype=self.cdtype)
        mix_const[1::2, 0, 0] = 1.0  # odd patterns leave the two edge modes untouched
        mix_const[1::2, N - 1, N - 1] = 1.0

        # ---- phase -> (layer, mode) placement
        idx_v1 = list(range(0, N, 2))
        idx_v2 = list(range(1, N - 1, 2))
        layer_specs = [(False, idx_v1), (True, idx_v1), (False, idx_v2), (True, idx_v2)]
        phase_pos = torch.full((P,), -1, dtype=torch.long)
        int_ptr, ext_ptr = 0, P // 2
        for ii in range(n_layers):
            is_internal, modes = layer_specs[ii % 4]
            ptr = int_ptr if is_internal else ext_ptr
            for k, mode in enumerate(modes):
                phase_pos[ptr + k] = ii * N + mode
            if is_internal:
                int_ptr += len(modes)
            else:
                ext_ptr += len(modes)
        if (phase_pos < 0).any():
            raise RuntimeError("Phase placement does not cover all phases: unsupported number of modes.")

        self.register_buffer("_mix_index", mix_index, persistent=False)
        self.register_buffer("_mix_const", mix_const.reshape(-1), persistent=False)
        self.register_buffer("_phase_pos", phase_pos, persistent=False)

    def _compute_mixing_layer(self) -> torch.Tensor:
        """
        Generate the static mixing layers (directional couplers) for the Clements
        architecture using precomputed scatter indices. Phase shift layers are excluded.

        Returns
        -------
        torch.Tensor
            Tensor of mixing matrices ``M`` of shape ``(2 * n_modes, n_modes, n_modes)``.
        """
        N = self.n_modes
        sigma = (self.sigma if self.unbalanced_beam_splitters else self.sigma.detach()).to(dtype=self.dtype)

        c = torch.cos(sigma)
        s = torch.sin(sigma)
        zeros = torch.zeros_like(c)
        diag = torch.complex(c, zeros)
        off = torch.complex(zeros, s)

        vals = torch.cat([diag, diag, off, off])
        mix_const = self._mix_const if self._mix_const.device == sigma.device else self._mix_const.to(sigma.device)
        mix_index = self._mix_index if self._mix_index.device == sigma.device else self._mix_index.to(sigma.device)

        M_pat = mix_const.index_copy(0, mix_index, vals).view(N, N, N)
        # Each MZI uses the same splitting matrix twice; expand avoids duplicating storage.
        return M_pat.unsqueeze(1).expand(N, 2, N, N).reshape(2 * N, N, N)

    def U_from_phases(self, phases: torch.Tensor) -> torch.Tensor:
        """
        Calculate the unitary matrix representation of the processor from the
        provided optical phases.

        Phases are split into internal (``0`` to ``n_phases // 2 - 1``) and
        external (``n_phases // 2`` to ``n_phases - 1``) and applied alternately
        across even (V1) and odd (V2) mode layers.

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

        is_1d = phases.ndim == 1
        phases = phases.to(device=self.device, dtype=self.dtype)
        if is_1d:
            phases = phases.unsqueeze(0)

        U = self._propagate(phases @ self.phase_map.T).contiguous()
        return U.squeeze(0) if is_1d else U

    def _forward_unitary(self, phases: torch.Tensor) -> torch.Tensor:
        # ``phases`` already went through the phase map (folded into the cross-talk matrix by Mesh.forward)
        return self._propagate(phases)

    def _propagate(self, phases: torch.Tensor) -> torch.Tensor:
        """
        Propagate light through the mesh given remapped phases of shape ``(B, n_phases)``,
        returning a ``(B, N, N)`` view.

        All ``2 * N`` phase screens are built in a single vectorized step, and the batch
        dimension is folded into the columns of ``U`` of shape ``(N, B, N)`` so each
        layer reduces to an elementwise row scaling followed by a single ``(N, N) @ (N, B*N)``
        GEMM.
        """
        B = phases.shape[0]
        N, L = self.n_modes, self.n_mixing_layers

        E = torch.complex(torch.cos(phases), torch.sin(phases))
        screens = torch.ones(L * N, B, dtype=self.cdtype, device=phases.device)
        screens = screens.index_copy(0, self._phase_pos, E.T).view(L, N, B)

        screens = screens.unbind(0)
        # Every pair of consecutive mixing layers shares the same matrix M[2*p] == M[2*p + 1]
        Ms = self.M[::2].unbind(0)

        # First layer acts on the identity: (M_0 @ diag(d_0))[i, j] = M_0[i, j] * d_0[j]
        d0 = screens[0].T.contiguous()
        U = Ms[0].unsqueeze(1) * d0.unsqueeze(0)
        for l in range(1, L):
            U = U * screens[l].unsqueeze(2)
            U = torch.mm(Ms[l >> 1], U.reshape(N, B * N)).view(N, B, N)
        return U.permute(1, 0, 2)

    def phases_from_U(
        self, U_target: torch.Tensor, target_infidelity: float = 1e-6, verbose: bool = False, **kwargs
    ) -> torch.Tensor:
        """
        Decompose a target unitary matrix into the phases of the Clements mesh.

        Parameters
        ----------
        U_target : torch.Tensor
            Target unitary matrix. Shape ``(n_modes, n_modes)`` or ``(B, n_modes, n_modes)``.
        target_infidelity : float, optional
            Tolerance for the unitarity check during decomposition. Default is ``1e-6``.
        verbose : bool, optional
            If True, prints decomposition progress and reachability diagnostics.
            Default is False.

        Returns
        -------
        torch.Tensor
            Tensor of phases in ``[0, 2π)`` matching the mesh configuration.
            Shape ``(n_phases,)`` or ``(B, n_phases)``.
        """
        is_2d = U_target.ndim == 2
        if is_2d:
            U_target = U_target.unsqueeze(0)

        _, Tlist = self.decompose(U=U_target, tol=target_infidelity, verbose=verbose)

        th = torch.stack([t.theta for t in Tlist], dim=1)
        ph = torch.stack([t.phi for t in Tlist], dim=1)
        phases = torch.cat([th, ph], dim=1)

        # Remapping redundant external phases (excluding the first n_modes / 2, not involved in any MZI ring)
        idx_start = self.n_modes // 2
        idx_end = self.n_modes - 1
        offset = self.n_phases // 2
        delta = int(self.n_modes // 2 - 1)
        counter = 1

        for ii in range(idx_start + offset, idx_end + offset):
            for k in range(counter):
                phases[:, ii + (k + 1) * delta] -= phases[:, ii]
            counter += 2

        phases.remainder_(2 * torch.pi)
        return phases.squeeze(0) if is_2d else phases

    @staticmethod
    def _mzi_2x2(
        theta: torch.Tensor,
        phi: torch.Tensor,
        sigma: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the four non-trivial complex entries ``(t00, t01, t10, t11)`` of a 2x2 MZI block."""
        cs = torch.cos(sigma)
        ss = torch.sin(sigma)
        c2 = cs * cs
        s2 = ss * ss
        sin2s = 2.0 * cs * ss

        e_itheta = torch.complex(torch.cos(theta), torch.sin(theta))
        half_theta = 0.5 * theta
        cos_half = torch.cos(half_theta)
        e_ihalf = torch.complex(cos_half, torch.sin(half_theta))
        e_iphi = torch.complex(torch.cos(phi), torch.sin(phi))

        t00 = e_iphi * (e_itheta * c2 - s2)
        t01 = 1j * e_ihalf * (cos_half * sin2s)
        t10 = e_iphi * t01
        t11 = c2 - e_itheta * s2
        return t00, t01, t10, t11

    @staticmethod
    def mzi_matrix(
        m: int,
        n: int,
        theta: torch.Tensor,
        phi: torch.Tensor,
        sigma: torch.Tensor,
        N: int,
    ) -> torch.Tensor:
        """Build a batch ``(B,)`` of ``N x N`` MZI unitary matrices.

        The non-trivial 2×2 block at column/row indices ``(m, n)`` is defined by::

            T[m,m] = exp(iφ) * (exp(iθ)cos²(σ) - sin²(σ))
            T[m,n] = i * exp(iθ/2) * cos(θ/2) * sin(2σ)
            T[n,m] = i * exp(i(φ + θ/2)) * cos(θ/2) * sin(2σ)
            T[n,n] = cos²(σ) - exp(iθ)sin²(σ)

        Parameters
        ----------
        m : int
            Index of the first affected mode.
        n : int
            Index of the second affected mode (typically ``n = m + 1``).
        theta : torch.Tensor, shape ``(B,)``
            Internal phase angles.
        phi : torch.Tensor, shape ``(B,)``
            External phase angles.
        sigma : torch.Tensor
            Beam splitter angle.
        N : int
            Matrix size.

        Returns
        -------
        torch.Tensor, shape ``(B, N, N)``
            Batch of MZI unitary matrices.

        Sources
        -------
        "Mitigating linear optics imperfections via port allocation and compilation"
        https://arxiv.org/html/2103.03183v1
        """
        B = theta.shape[0]
        dtype = _COMPLEX_OF[theta.dtype]
        t00, t01, t10, t11 = Clements._mzi_2x2(theta, phi, sigma)

        T = torch.zeros((B, N, N), dtype=dtype, device=theta.device)
        T.diagonal(dim1=-2, dim2=-1).fill_(1.0)
        T[:, m, m] = t00
        T[:, m, n] = t01
        T[:, n, m] = t10
        T[:, n, n] = t11
        return T

    @staticmethod
    def mzi_matrix_dag(
        m: int,
        n: int,
        theta: torch.Tensor,
        phi: torch.Tensor,
        sigma: torch.Tensor,
        N: int,
    ) -> torch.Tensor:
        """
        Compute the conjugate transpose of an MZI matrix batch.

        Parameters
        ----------
        m : int
            Index of the first affected mode.
        n : int
            Index of the second affected mode (``n = m + 1``).
        theta : torch.Tensor, shape ``(B,)``
            Internal phase angles.
        phi : torch.Tensor, shape ``(B,)``
            External phase angles.
        sigma : torch.Tensor
            Beam splitter angle.
        N : int
            Matrix size.

        Returns
        -------
        torch.Tensor, shape ``(B, N, N)``
            Conjugate transpose ``T(m, n, θ, φ, σ)^†``.
        """
        B = theta.shape[0]
        dtype = _COMPLEX_OF[theta.dtype]
        t00, t01, t10, t11 = Clements._mzi_2x2(theta, phi, sigma)

        T_dag = torch.zeros((B, N, N), dtype=dtype, device=theta.device)
        T_dag.diagonal(dim1=-2, dim2=-1).fill_(1.0)
        T_dag[:, m, m] = t00.conj()
        T_dag[:, m, n] = t10.conj()
        T_dag[:, n, m] = t01.conj()
        T_dag[:, n, n] = t11.conj()
        return T_dag

    @staticmethod
    def _phases_null_right(row: int, col: int, W: torch.Tensor, sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Solve for ``(theta, phi)`` such that ``(W @ T^†)[row, col] = 0``.

        Parameters
        ----------
        row : int
            Row index of the element to annihilate.
        col : int
            Column index of the element to annihilate.
        W : torch.Tensor, shape ``(B, N, N)``
            Current working matrix batch.
        sigma : torch.Tensor
            Beam splitter angle.

        Returns
        -------
        theta : torch.Tensor, shape ``(B,)``
            Internal phase angles in ``[0, 2π)``.
        phi : torch.Tensor, shape ``(B,)``
            External phase angles in ``[0, 2π)``.
        """
        a = W[:, row, col]
        b = W[:, row, col + 1]

        cs = torch.cos(sigma)
        ss = torch.sin(sigma)
        c2 = cs * cs
        s2 = ss * ss
        sin2s = 2.0 * cs * ss

        abs_a = a.abs()
        abs_b = b.abs()
        s = (abs_a / torch.hypot(abs_a, abs_b).clamp_min(torch.finfo(abs_a.dtype).tiny)) / sin2s
        theta = 2.0 * torch.acos(s.clamp(-1.0, 1.0))

        phi = (
            -torch.angle(b * a.conj())
            - torch.pi / 2
            + 0.5 * theta
            + torch.atan2(-c2 * torch.sin(theta), -s2 + c2 * torch.cos(theta))
        )

        return torch.remainder(theta, 2 * torch.pi), torch.remainder(phi, 2 * torch.pi)

    @staticmethod
    def _phases_null_left(row: int, col: int, W: torch.Tensor, sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Solve for ``(theta, phi)`` such that ``(T @ W)[row + 1, col] = 0``.

        Parameters
        ----------
        row : int
            Row index such that ``W[row + 1, col]`` is the element to annihilate.
        col : int
            Column index of the element to annihilate.
        W : torch.Tensor, shape ``(B, N, N)``
            Current working matrix batch.
        sigma : torch.Tensor
            Beam splitter angle.

        Returns
        -------
        theta : torch.Tensor, shape ``(B,)``
            Internal phase angles in ``[0, 2π)``.
        phi : torch.Tensor, shape ``(B,)``
            External phase angles in ``[0, 2π)``.
        """
        a = W[:, row + 1, col]
        b = W[:, row, col]

        cs = torch.cos(sigma)
        ss = torch.sin(sigma)
        c2 = cs * cs
        s2 = ss * ss
        sin2s = 2.0 * cs * ss

        abs_a = a.abs()
        abs_b = b.abs()
        s = (abs_a / torch.hypot(abs_a, abs_b).clamp_min(torch.finfo(abs_a.dtype).tiny)) / sin2s
        theta = 2.0 * torch.acos(s.clamp(-1.0, 1.0))

        phi = (
            -torch.angle(b * a.conj())
            + torch.pi / 2
            - 0.5 * theta
            + torch.atan2(-s2 * torch.sin(theta), c2 - s2 * torch.cos(theta))
        )

        return torch.remainder(theta, 2 * torch.pi), torch.remainder(phi, 2 * torch.pi)

    @staticmethod
    def _push_left_to_right(
        m: int,
        n: int,
        W: torch.Tensor,
        theta: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        """
        Convert a left MZI op into an equivalent right MZI op by solving for
        ``phi_new`` such that ``(W @ T(m, n, theta, phi_new)^†)[m, n] = 0``.

        Parameters
        ----------
        m : int
            Index of the first affected mode.
        n : int
            Index of the second affected mode (``n = m + 1``).
        W : torch.Tensor, shape ``(B, N, N)``
            Working matrix batch after undoing the left application.
        theta : torch.Tensor, shape ``(B,)``
            Unchanged internal phase angles.
        sigma : torch.Tensor
            Beam splitter angle.

        Returns
        -------
        torch.Tensor, shape ``(B,)``
            New external phase angles ``phi_new`` for the equivalent right op.
        """
        cs = torch.cos(sigma)
        ss = torch.sin(sigma)
        c2 = cs * cs
        s2 = ss * ss

        phi_new = (
            -torch.angle(W[:, m, n] * W[:, m, m].conj())
            + torch.pi / 2
            - 0.5 * theta
            + torch.atan2(-s2 * torch.sin(theta), c2 - s2 * torch.cos(theta))
        )

        return torch.remainder(phi_new, 2 * torch.pi)

    @torch.no_grad()
    def decompose(
        self,
        U: torch.Tensor,
        tol: float = 1e-11,
        verbose: bool = False,
    ) -> tuple[torch.Tensor, list[MZIOp]]:
        """
        Batched Clements decomposition of a unitary matrix batch.

        Factorises each matrix in the batch as::

            U = D @ T_1 @ T_2 @ ... @ T_K

        where ``D`` is a diagonal unitary and every ``T_k`` is a right-multiplication MZI,
        using in-place 2-row / 2-column updates on the working matrix ``W``.

        Parameters
        ----------
        U : torch.Tensor, shape ``(B, N, N)``
            Batch of ``B`` unitary ``N x N`` matrices to decompose.
        tol : float, optional
            Absolute tolerance for the unitarity check. Default is ``1e-11``.
        verbose : bool, optional
            Flag for printing decomposition information. Default is False.

        Returns
        -------
        D : torch.Tensor, shape ``(B, N, N)``
            Diagonal unitary batch.
        right_ops : list[MZIOp]
            All MZI ops sorted by mesh index.

        Raises
        ------
        ValueError
            If one or more matrices in the batch are not unitary.
        """
        cdtype = self.cdtype
        U = U.to(device=self.device, dtype=cdtype)
        B, _, N = U.shape

        # Unitarity check: U @ U^dag ~= I
        UUd = torch.bmm(U, torch.adjoint(U))
        eye = torch.eye(N, dtype=cdtype, device=self.device)
        if not torch.allclose(UUd, eye, atol=tol, rtol=0):
            raise ValueError("One or more matrices in the batch are not unitary.")
        del UUd

        W: torch.Tensor = U.clone()
        right_ops: list[MZIOp] = []  # ops applied as W <- W @ T^dag
        left_ops: list[MZIOp] = []  # ops applied as W <- T @ W

        start_idx = 0
        end_idx = self.n_phases // 2 - 1
        step_stride = self.n_modes // 2 - 1

        if verbose:
            print(f"[{'INFO':<7}] Beginning unitary decomposition...")

        for k, i in enumerate(range(N - 2, -1, -1)):
            if k % 2 == 0:  # RIGHT ops: zero W[row, col] via W <- W @ T(col, col+1)^dag
                for counter, j in enumerate(reversed(range(N - 1 - i))):
                    row, col = i + j + 1, j
                    idx = start_idx + step_stride * counter
                    sigma = self.sigma[idx]
                    theta, phi = self._phases_null_right(row, col, W, sigma)
                    right_ops.append(MZIOp(m=col, n=col + 1, theta=theta, phi=phi, sigma=sigma, index=idx))

                    t00, t01, t10, t11 = self._mzi_2x2(theta, phi, sigma)
                    w_m = W[:, :, col].clone()
                    w_n = W[:, :, col + 1]
                    W[:, :, col] = w_m * t00.conj().unsqueeze(1) + w_n * t01.conj().unsqueeze(1)
                    W[:, :, col + 1] = w_m * t10.conj().unsqueeze(1) + w_n * t11.conj().unsqueeze(1)

                start_idx += 1

            else:  # LEFT ops: zero W[row+1, col] via W <- T(row, row+1) @ W
                for counter, j in enumerate(range(N - 1 - i)):
                    row, col = i + j, j
                    idx = end_idx - step_stride * counter
                    sigma = self.sigma[idx]
                    theta, phi = self._phases_null_left(row, col, W, sigma)
                    left_ops.append(MZIOp(m=row, n=row + 1, theta=theta, phi=phi, sigma=sigma, index=idx))

                    t00, t01, t10, t11 = self._mzi_2x2(theta, phi, sigma)
                    w_m = W[:, row, :].clone()
                    w_n = W[:, row + 1, :]
                    W[:, row, :] = t00.unsqueeze(1) * w_m + t01.unsqueeze(1) * w_n
                    W[:, row + 1, :] = t10.unsqueeze(1) * w_m + t11.unsqueeze(1) * w_n

                end_idx -= 1

        if verbose:
            diff = torch.abs(W - torch.diag_embed(torch.diagonal(W, dim1=-2, dim2=-1)))
            n_non_diag = int((diff > 1e-12).any(dim=(-2, -1)).sum().item())
            if n_non_diag:
                print(
                    f"[{'WARNING':<7}] Reachability check failed\n"
                    f"{'':<10}{n_non_diag} of {B} matrices are unreachable (splitting ratio imperfections)."
                )
            else:
                print(f"[{'INFO':<7}] Reachability check passed: all {B} matrices are reachable.")

        # Convert each LEFT op into an equivalent RIGHT op
        for op in reversed(left_ops):
            t00, t01, t10, t11 = self._mzi_2x2(op.theta, op.phi, op.sigma)

            # Undo the left application: W <- T^dag @ W
            w_row_m = W[:, op.m, :].clone()
            w_row_n = W[:, op.n, :]
            W[:, op.m, :] = t00.conj().unsqueeze(1) * w_row_m + t10.conj().unsqueeze(1) * w_row_n
            W[:, op.n, :] = t01.conj().unsqueeze(1) * w_row_m + t11.conj().unsqueeze(1) * w_row_n

            # Compute phi_new that re-zeroes W[m, n] via a right op (theta and sigma are unchanged)
            phi_new = self._push_left_to_right(m=op.m, n=op.n, W=W, theta=op.theta, sigma=op.sigma)
            dphi = phi_new - op.phi
            phase_shift = torch.complex(torch.cos(dphi), torch.sin(dphi))
            t00_new = phase_shift * t00
            t10_new = phase_shift * t10

            # Apply the equivalent right op: W <- W @ T(theta, phi_new)^dag
            w_col_m = W[:, :, op.m].clone()
            w_col_n = W[:, :, op.n]
            W[:, :, op.m] = w_col_m * t00_new.conj().unsqueeze(1) + w_col_n * t01.conj().unsqueeze(1)
            W[:, :, op.n] = w_col_m * t10_new.conj().unsqueeze(1) + w_col_n * t11.conj().unsqueeze(1)

            right_ops.append(MZIOp(m=op.m, n=op.n, theta=op.theta, phi=phi_new, sigma=op.sigma, index=op.index))

        if verbose:
            print(f"[{'INFO':<7}] Unitary decomposition completed.")

        return W, sorted(right_ops, key=lambda x: x.index)


class Bell(Mesh):
    """
    A photonic processor built according to the Bell scheme.

    The number of modes can be specified (it must be EVEN in this version).
    Multiple configurations of phases can be calculated at the same time.
    Thermo-optic phase actuation is also considered in the terms of
    squared currents applied to phase-shifters; phase-shifters are present for
    a subset of the available phase terms.

    Parameters
    ----------
    n_modes : int
        Number of modes (must be even).
    calibration_file : str, optional
        Path to a pickle file containing the hardware calibration data.
    """

    def __init__(
        self,
        n_modes: int,
        calibration_file: str | None = None,
        non_linear: bool = False,
        unbalanced_beam_splitters: bool = False,
    ) -> None:
        super().__init__(
            n_modes=n_modes,
            calibration_file=calibration_file,
            non_linear=non_linear,
            unbalanced_beam_splitters=unbalanced_beam_splitters,
        )

    def _generate_masks(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Generate the boolean masks for the Bell architecture, specifying which
        phases and cross-talk elements are physically implemented.

        Returns
        -------
        tuple of np.ndarray
            A tuple containing (static_phases_mask, xtalk_mask).
        """
        # Mask for phases and currents that relate the actual free parameters of calibration to the available ones
        static_phases_mask = np.ones((self.n_modes, self.n_modes - 1))  # n(n-1) overall phases
        static_phases_mask[0, :] = 0  # In the first layer we act only on the even ones
        static_phases_mask[0, ::2] = 1
        static_phases_mask[-1, :] = 0  # In the last layer we act only on the odd ones
        static_phases_mask[-1, 1::2] = 1
        static_phases_mask = static_phases_mask.reshape(-1).astype(bool)  # Reshape into 1D array of bool

        # Mask for cross-talk coefficients
        xtalk_mask = np.ones(
            (self.n_modes, self.n_modes - 1, self.n_modes - 1)
        )  # We set a general framework of n layers with (n-1)x(n-1) coeff.
        xtalk_mask[0, :, :] = 0  # In the first layer we act only on the even modes
        xtalk_mask[-1, :, :] = 0  # In the last layer we act only on the odd ones
        xtalk_mask[0, ::2, ::2] = 1
        xtalk_mask[-1, 1::2, 1::2] = 1
        xtalk_mask = sp.linalg.block_diag(*xtalk_mask)  # Reshape into 2D array of bool

        return static_phases_mask, xtalk_mask

    @property
    def n_mixing_layers(self) -> int:
        return self.n_modes + 1  # Number of mixing layers (EXCLUDING the phase blocks)

    def _compute_mixing_layer(self) -> torch.Tensor:
        """
        Generate the static mixing layers (directional couplers) for the Bell
        architecture. Phase shift layer are excluded.

        Returns
        -------
        tuple
            A tuple containing the number of mixing layers (int) and
            the 3D array of matrices M (np.ndarray).
        """
        refl = 0.5
        trasm = 1.0 - refl
        BS = np.array([[np.sqrt(trasm), 1j * np.sqrt(refl)], [1j * np.sqrt(refl), np.sqrt(trasm)]])

        # First kind of beam-splitter layer (V1)
        V1 = BS
        for ii in range(1, self.n_modes // 2):
            V1 = sp.linalg.block_diag(V1, BS)

        # Second kind of beam-splitter layer (V2)
        V2 = np.array([[1]])
        for ii in range(1, self.n_modes // 2):
            V2 = sp.linalg.block_diag(V2, BS)
        V2 = sp.linalg.block_diag(V2, np.array([[1]]))

        # Array of matrices that describe the processor (mixing layers)
        M = np.zeros((self.n_mixing_layers, self.n_modes, self.n_modes), dtype=np.complex128)

        # Populate M
        for ii in range(1, self.n_mixing_layers, 2):
            M[ii - 1, :, :] = V1 @ V2
            M[ii, :, :] = V2 @ V1
        M[0, :, :] = V1
        M[self.n_modes, :, :] = V2

        return M

    def U_from_phases(self, phases: torch.Tensor) -> torch.Tensor:
        """
        Calculate the 2D unitary matrix representation of the processor on the
        basis of the provided phase array.

        Only n_modes-1 phases per layer are considered; this is sufficiently general
        because it defines the unitary apart from a global phase term. Supports
        batch calculations (B, n_modes, n_modes) simultaneously.

        Parameters
        ----------
        phases : torch.Tensor
            Tensor of optical phases in rad. Shape (n_phases,) or (B, n_phases).

        Returns
        -------
        torch.Tensor
            The complex unitary matrix resulting from the propagation.
            Shape (n_modes, n_modes) or (B, n_modes, n_modes).

        Raises
        ------
        ValueError
            If the last dimension of the input array does not match the
            expected number of phases for the mesh.
        """
        # Check dimension to guarantee vectorial shape
        phases = phases.to(self.device)
        is_1d = phases.ndim == 1
        if is_1d:
            phases = phases.unsqueeze(0)

        # Input validation
        if phases.shape[-1] != self.n_phases:
            raise ValueError(f"Dimension mismatch: expected {self.n_phases} elements, found {phases.shape[-1]}.")

        B = phases.shape[0]

        # (B, N, N) identity array
        U = torch.eye(self.n_modes, dtype=self.cdtype, device=phases.device).unsqueeze(0).repeat(B, 1, 1)

        # Vectorized propagation
        for ii in range(self.n_mixing_layers - 1):
            # Multiplication by the current mixing layer
            U = torch.matmul(self.M[ii], U)

            # Extract phases for the current layer
            # Each layer has exactly (n_modes - 1) phases
            start_idx = ii * (self.n_modes - 1)
            end_idx = (ii + 1) * (self.n_modes - 1)
            layer_phases = phases[:, start_idx:end_idx]

            # Broadcasting: add a column axis to correctly multiply rows
            phase_multiplier = torch.exp(1j * layer_phases.to(self.cdtype)).unsqueeze(2)

            # PYTORCH TRICK: Avoid in-place operations for Autograd compatibility
            # Split and concatenate tensors instead of U[:, 0:N-1, :] = ...
            U_top = U[:, 0 : (self.n_modes - 1), :] * phase_multiplier
            U_bottom = U[:, (self.n_modes - 1) :, :]
            U = torch.cat([U_top, U_bottom], dim=1)

        # Last layer
        U = torch.matmul(self.M[-1], U)

        return U.squeeze(0) if is_1d else U

    def phases_from_U(
        self,
        U_target: torch.Tensor,
        max_iter: int = 100000,
        target_infidelity: float = 1e-6,
        plot_graph: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """
        Given a unitary matrix U_target, finds the phases that implement it
        with the UPP.

        Actually, to find the matrix more phases are used internally.
        Then, phases that are not used in the processor are simplified.
        The final matrix adheres to the target one only up to input/output
        phase terms. Fully supports batch processing for B matrices simultaneously.

        Parameters
        ----------
        U_target : torch.Tensor
            Target unitary matrix. Shape (n_modes, n_modes) or (B, n_modes, n_modes).
        max_iter : int, optional
            Maximum number of iterations.
        target_infidelity : float, optional
            Target infidelity threshold to stop the optimization.
        plot_graph : bool, optional
            If True, plots the infidelity trend over iterations.

        Returns
        -------
        torch.Tensor
            The tensor of optimal phases in rad. Shape (n_phases,) or (B, n_phases).
        """
        # Check dimension to guarantee vectorial shape
        U_target = U_target.to(self.device)
        is_2d = U_target.ndim == 2
        if is_2d:
            U_target = U_target.unsqueeze(0)

        # Useful definitions
        B = U_target.shape[0]
        n_matrices = self.n_mixing_layers + 1  # Number of mixing matrices + the inverse of the target

        # Array of mixing matrices with inv_target at the end, over B batches
        v_matrices = torch.zeros(
            (B, n_matrices, self.n_modes, self.n_modes), dtype=self.cdtype, device=U_target.device
        )
        v_matrices[:, :-1] = self.M.unsqueeze(0)
        v_matrices[:, -1] = torch.adjoint(U_target)

        # Phase terms are introduced before each V matrix in this
        # decomposition; they are here initialized to random values
        rand_angles = (
            torch.rand(B, self.n_modes + 2, self.n_modes, dtype=self.dtype, device=U_target.device) * 2 * torch.pi
        )
        phase_terms = torch.exp(1j * rand_angles)

        # Start the iterative decomposition
        print(f"Iterative phases optimization (Batch size: {B})")
        fidelity_monitor = torch.zeros((B, max_iter), device=U_target.device)

        for step in range(max_iter):
            buffer_matrix = (
                torch.eye(self.n_modes, dtype=self.cdtype, device=U_target.device).unsqueeze(0).repeat(B, 1, 1)
            )

            # Calculates the matrix product
            for ii in range(n_matrices):
                # Multiply rows (First phases)
                buffer_matrix = buffer_matrix * phase_terms[:, ii, :].unsqueeze(2)
                # Then mixing matrix
                buffer_matrix = torch.matmul(v_matrices[:, ii, :, :], buffer_matrix)

            # Vectorized fidelity check (Batch trace over inner axes)
            trace_b = torch.einsum('bii->b', buffer_matrix)
            fid = torch.abs(trace_b / self.n_modes) ** 2
            fidelity_monitor[:, step] = fid

            # If it is high enough it stops cycling
            if torch.all((1 - fid) < target_infidelity):
                fidelity_monitor = fidelity_monitor[:, :step]
                break

            if step > 0 and step % 1000 == 0:
                print(f"Iteration {step} - Max Infidelity: {torch.max(1 - fid).item():.2e}")

            # If not, it performs another update cycle of all matrices
            for ii in range(n_matrices):
                # Multiplication along columns to expose phases
                buffer_matrix = buffer_matrix * torch.conj(phase_terms[:, ii, :]).unsqueeze(1)

                # Update phase list
                diagonal = torch.diagonal(buffer_matrix, dim1=1, dim2=2).conj()
                phase_terms[:, ii, :] = diagonal / torch.abs(diagonal)

                # Multiplication along rows to apply new phases
                buffer_matrix = buffer_matrix * phase_terms[:, ii, :].unsqueeze(2)

                # Removes next mixing layer
                buffer_matrix = torch.matmul(v_matrices[:, ii, :, :], buffer_matrix)
                buffer_matrix = torch.matmul(buffer_matrix, torch.adjoint(v_matrices[:, ii, :, :]))

        # Vectorized cleanup and restoration
        phase_terms = torch.angle(phase_terms)  # Phases are now real numbers
        phase_terms = phase_terms - phase_terms[:, :, -1].unsqueeze(2)  # Subtract the phase of the last mode
        phase_terms = phase_terms[:, 1:-1, :]  # Remove external phases

        phase_terms[:, 0, ::2] -= phase_terms[:, 0, 1::2]  # First layer only even modes
        phase_terms[:, 0, 1::2] = 0.0

        phase_terms[:, -1, 1 : self.n_modes - 1 : 2] -= phase_terms[
            :, -1, 2 : self.n_modes - 1 : 2
        ]  # Last layer only odd modes
        phase_terms[:, -1, : self.n_modes - 1 : 2] = 0.0

        phase_terms = phase_terms[:, :, :-1]  # Removes last mode
        phases = phase_terms.reshape(B, -1)
        phases = phases % (2 * torch.pi)

        # Check dimension in order to provide always squeezed shape
        if is_2d:
            phases = phases[0]
            fidelity_monitor = fidelity_monitor[0]

        # Output for debug
        if plot_graph:
            fig, ax = plt.subplots()
            ax.semilogy((1 - fidelity_monitor.detach().cpu().numpy()).T)
            ax.set_xlabel("Iteration number")
            ax.set_ylabel("Infidelity")
            ax.set_title("Decomposition convergence diagram")
            ax.grid(True, linestyle=":", alpha=0.6)
            plt.show()

        return phases


if __name__ == "__main__":

    import time
    import traceback

    from calippo.tools import fidelity, get_haar_unitary, make_real_border

    processor = None

    try:
        n = 24
        batch_size = 1000
        dtype = torch.float32
        plot = True

        # Initialize the processor activating the non-linear model
        processor = Clements(n_modes=n, non_linear=True, unbalanced_beam_splitters=True, dtype=dtype)

        # Generate a batch of Haar random unitaries (and make them "real-bordered")
        u_target_raw = get_haar_unitary(n, batch_size, dtype=dtype)
        u_target, _, _ = make_real_border(u_target_raw)

        # Decomposition and Current-from-Phases Calculation
        print(" Decomposition ".center(55, '-'))
        start_t = time.perf_counter()
        phases_target = processor.phases_from_U(u_target, plot_graph=True)
        currents_target = processor.currents_from_phases(phases_target)
        print(f"  Batch size: {batch_size}\n" f"  Matrix-to-currents in {time.perf_counter()-start_t:.3f} s")

        # Experimental matrix retrieval
        print(" Propagation ".center(55, '-'))
        start_t = time.perf_counter()
        phases_exp = processor.phases_from_currents(currents_target)
        u_exp_raw = processor.U_from_phases(phases_exp)
        print(f"  Batch size: {batch_size}\n" f"  Currents-to-matrix in {time.perf_counter()-start_t:.3f} s")

        # Fidelity Calculation
        u_exp, _, _ = make_real_border(u_exp_raw)
        fids = fidelity(u_target, u_exp)

        print(" Fidelity calculation ".center(55, '-'))
        print(
            f"  mean:    {fids.mean():.10f}\n"
            f"  min/max: {fids.min():.10f} / {fids.max():.10f}\n"
            f"  shape:   {list(fids.shape)}\n"
            f"  dtype:   {fids.dtype}\n"
        )
        print('-' * 55)

        if plot:
            plt.figure()
            plt.hist(fids.tolist(), bins=50, alpha=0.5, edgecolor='k')
            plt.title("Fidelity distribution")
            plt.xlabel("Fidelity [a.u.]")
            plt.ylabel("Frequency")
            plt.show()

        if torch.all(fids > 0.999):
            print("Test PASSED:\nDecomposition and propagation are accurate.")
        else:
            print("Warning: Fidelity is below the expected threshold.")
        print("-" * 55)

    except Exception as e:
        traceback.print_exc()

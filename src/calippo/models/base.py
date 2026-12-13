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

import torch

from calippo.models.decomposition import _COMPLEX_OF, ClementsDecompositionMixin
from calippo.tools import get_device
from calippo.train_logger import Log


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
        verbose: bool = True,
    ) -> None:
        super().__init__()

        if n_modes % 2 != 0:
            n_modes -= 1
            Log.error("Modes must be EVEN for this version. We shall take {n_modes} modes.")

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
        # TODO: make two properties for static_phases_mask and xt_mask
        xt_sign = self._generate_xtalk_sign()
        sp_mask, xt_mask = self._generate_masks()
        self.register_buffer("xtalk_sign", xt_sign, persistent=False)
        self.register_buffer("static_phases_mask", sp_mask)
        self.register_buffer("xtalk_mask", xt_mask)

        # Static (non-trainable) lookup structures used by the fast forward pass. They are non-persistent, so
        # state_dict() / checkpoints are exactly the same as before.
        self.register_buffer("phase_map", self._generate_phase_map(), persistent=False)
        self._build_mixing_structure()
        self._M_key = None  # cache key of the last mixing-layer build (see _refresh_mixing_layer)

        # Initialize processor parameters (static_phases, xtalk, nl_factor, sigma, M)
        self.initialize_processor(calibration_file=calibration_file)

        # Move all the parameters and buffers to the selected device
        self.to(get_device(device))  # moves parameters and every registered buffer (masks, M, lookup tables)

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
            )

    def initialize_processor(self, calibration_file: str | None = None) -> None:
        """Initialize or re-initialize processor parameters.

        This method orchestrates the parameter initialization flow:
        - If calibration_file is provided, reads calibration data
        - Otherwise, computes initial cross-talk matrix using architecture-specific method
        - Registers all parameters (static_phases, xtalk, nl_factor, sigma)
        - Computes initial mixing layer M

        Parameters
        ----------
        calibration_file : str, optional
            Path to a pickle file containing hardware calibration data.
            If None, an ideal calibration with architecture-specific cross-talk is initialized.
        """
        if calibration_file is not None:
            sp, xt, nl, sigma = self.read_calibration(calibration_file)
        else:
            # Compute architecture-specific initial cross-talk matrix
            xt = self.compute_crosstalk_matrix(
                n_modes=self.n_modes,
                dtype=self.dtype,
                device=self.device,
            )
            # Apply mask to ensure sparsity pattern matches architecture
            xt = xt * self.xtalk_mask.to(self.dtype)
            sp = torch.zeros(self.n_phases, dtype=self.dtype, device=self.device)
            nl = torch.zeros(self.n_phases, dtype=self.dtype, device=self.device)
            sigma = torch.pi / 4 * torch.ones(self.n_phases // 2, dtype=self.dtype, device=self.device)

        # Register as torch.nn.Parameters to enable training
        self.static_phases = torch.nn.Parameter(sp)
        self.xtalk = torch.nn.Parameter(xt)
        self.nl_factor = torch.nn.Parameter(nl)
        self.sigma = torch.nn.Parameter(sigma)

        with torch.no_grad():
            self.register_buffer("M", self._compute_mixing_layer(), persistent=False)

    @property
    def training_parameters(self) -> int:
        """
        Count the number of trainable parameters based on model configuration.

        This accounts for:
        - static_phases: only used (masked) phases are trainable
        - xtalk: all non-zero elements in the mask
        - nl_factor: used phases when non_linear is True
        - sigma: half the phases when unbalanced_beam_splitters is True

        Returns
        -------
        int
            Total number of trainable parameters.
        """
        count = 0
        count += int(self.static_phases_mask.sum().item())
        count += int(self.xtalk_mask.sum().item())
        if self.non_linear:
            count += int(self.static_phases_mask.sum().item())
        if self.unbalanced_beam_splitters:
            count += self.n_phases // 2
        return count

    def _generate_xtalk_sign(self) -> torch.Tensor:
        """Generate the cross-talk sign matrix for the mesh architecture,
        encoding which phases and cross-talk elements are physically implemented
        and their interaction signs.

        Returns
        -------
        torch.Tensor
            A tensor of shape ``(n_phases, n_phases)`` with entries in ``{-1, 0, +1}``.
        """
        return self._xtalk_sign(self.n_modes, dtype=self.dtype)

    @staticmethod
    @abstractmethod
    def _xtalk_sign(n_modes: int, dtype: torch.dtype) -> torch.Tensor:
        """Generate the cross-talk sign matrix for the specific architecture.

        Parameters
        ----------
        n_modes : int
            Number of optical modes.
        dtype : torch.dtype
            Output data type.

        Returns
        -------
        torch.Tensor
            A tensor of shape ``(n_phases, n_phases)`` with entries in ``{-1, 0, +1}``.
        """
        pass

    @staticmethod
    @abstractmethod
    def compute_crosstalk_matrix(
        n_modes: int,
        xtalk_ampl: float = 0.06,
        decay: float = 0.20,
        **kwargs,
    ) -> torch.Tensor:
        """Compute initial cross-talk matrix for this architecture.

        Returns a matrix with the same sparsity pattern and signs as xtalk_sign,
        with physically plausible magnitudes.

        Parameters
        ----------
        n_modes : int
            Number of optical modes.
        xtalk_ampl : float, optional
            Self-heating current-squared to phase gain (rad/mA2). Default 0.06.
        decay : float, optional
            Geometric thermal decay factor per waveguide spacing. Default 0.20.
        **kwargs
            Architecture-specific additional parameters (e.g., col_decay for Clements).

        Returns
        -------
        torch.Tensor
            Cross-talk matrix of shape (n_phases, n_phases) matching xtalk_sign sparsity/signs.
        """
        pass

    @property
    def device(self) -> torch.device:
        """Device on which the mesh parameters and buffers currently live."""
        return self.static_phases_mask.device

    @property
    @abstractmethod
    def architecture(self) -> str:
        """Architecture name (e.g., 'bell', 'clements')."""
        pass

    def _generate_masks(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Generate the boolean masks for the mesh architecture, specifying
        which phases and cross-talk elements are physically implemented.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            A tuple containing ``(static_phases_mask, xtalk_mask)`` as boolean tensors.
        """
        xtalk_mask = self._generate_xtalk_sign().bool()
        static_phases_mask = xtalk_mask.diagonal().clone()

        return static_phases_mask, xtalk_mask

    @property
    @abstractmethod
    def n_mixing_layers(self) -> int:
        pass

    @abstractmethod
    def _compute_mixing_layer(self) -> torch.Tensor:
        pass

    @abstractmethod
    def _propagate(self, phases: torch.Tensor) -> torch.Tensor:
        pass

    def _generate_phase_map(self) -> torch.Tensor | None:
        """Constant (n_phases, n_phases) matrix R such that ``phases_eff = phases @ R.T`` applies the architecture's
        external-phase remapping. None (default) means no remapping is needed."""
        return None

    def _build_mixing_structure(self) -> None:
        """Precompute constant lookup buffers ``_mix_const`` / ``_mix_index`` for the ``N`` column coupler patterns."""
        N = self.n_modes
        half_N = N // 2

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

        self.register_buffer("_mix_index", mix_index, persistent=False)
        self.register_buffer("_mix_const", mix_const.reshape(-1), persistent=False)

    def _compute_column_couplers(self) -> torch.Tensor:
        """Build the ``N`` elementary directional coupler matrices of shape ``(n_modes, n_modes, n_modes)``."""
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

        return mix_const.index_copy(0, mix_index, vals).view(N, N, N)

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

        dtype = self.dtype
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

        is_1d = phases.ndim == 1

        phases = phases.to(device=self.device, dtype=self.dtype)
        if is_1d:
            phases = phases.unsqueeze(0)
        if self.phase_map is not None:
            phases = phases @ self.phase_map.T

        U = self._propagate(phases).contiguous()
        return U.squeeze(0) if is_1d else U

    @staticmethod
    @torch.no_grad()
    # def minimize_currents(target_diff, xtalk, max_iter=20, n_bisect=30, rtol=1e-3):
    #     """
    #     For every column b of target_diff (n, B) find the integer vector k_b such that
    #
    #         I2_b = inv(xtalk) @ (target_diff_b + 2*pi*k_b)  >=  0
    #
    #     has the smallest max(I2_b) (L_inf norm of the squared currents) that the search finds.
    #
    #     Each column is bisected on its own upper bound `num`. For a given `num`, k_b is
    #     built by a fixed-point repair: shift the target by +2*pi where I2 < 0 and by
    #     -2*pi where I2 > num. Every trial restarts from the best feasible solution found
    #     so far, and only the columns that still violate something are recomputed.
    #     A trial is abandoned as soon as an entry cannot be brought back into [0, num]
    #     by its own 2*pi shift (the repair would only oscillate).
    #
    #     Returns I2 with shape (n, B).
    #     """
    #     two_pi = 2 * torch.pi
    #     dtype = target_diff.dtype
    #     atol = 1e3 * torch.finfo(dtype).eps  # round-off tolerance on the bounds (avoids spurious 2*pi jumps at I2 ~ -1e-16)
    #
    #     # xtalk is fixed, so invert once and reuse for every solve
    #     xtalk_inv = torch.linalg.inv(xtalk)
    #     step = (two_pi * xtalk_inv.diagonal()).unsqueeze(1)  # change of I2[j] caused by its own +2*pi shift
    #
    #     best_target = target_diff.clone()
    #     best_I2 = xtalk_inv @ target_diff
    #     lo = torch.zeros(target_diff.shape[1], dtype=dtype, device=target_diff.device)
    #     hi = torch.full_like(lo, torch.inf)
    #
    #     for it in range(n_bisect + 1):
    #         # first pass: hi = inf -> num = inf, i.e. only the I2 >= 0 constraint (feasible start and first hi)
    #         num = 0.5 * (lo + hi)
    #         target, I2 = best_target.clone(), best_I2.clone()
    #
    #         for _ in range(max_iter):
    #             below = I2 < -atol
    #             above = I2 > num + atol  # num has shape (B,): broadcast along the rows
    #             stuck = (below & (I2 + step > num + atol)) | (above & (I2 - step < -atol))
    #             active = (below | above).any(dim=0) & ~stuck.any(dim=0)
    #             if not active.any():
    #                 break
    #             target = target + two_pi * (below.to(dtype) - above.to(dtype))
    #             I2[:, active] = xtalk_inv @ target[:, active]
    #
    #         feasible = ~((I2 < -atol) | (I2 > num + atol)).any(dim=0)
    #         if it == 0 and not feasible.all():
    #             raise RuntimeError("No feasible solution found: increase max_iter")
    #
    #         best_target = torch.where(feasible, target, best_target)
    #         best_I2 = torch.where(feasible, I2, best_I2)
    #         hi = torch.where(feasible, I2.amax(dim=0), hi)  # the true max can be below num
    #         lo = torch.where(feasible, lo, num)
    #
    #         if (hi - lo <= rtol * hi).all():
    #             break
    #
    #     return best_I2.clamp_(min=0)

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
        # phase_map is ONLY for decomposition (phases_from_U / U_from_phases).
        # Forward propagation uses physical heater basis; _propagate handles placement.
        phases = torch.addmm(sp_active, I2.to(self.device), xt_active.T)

        # update the mixing layer matrix
        if self.unbalanced_beam_splitters:
            self._refresh_mixing_layer()

        U = torch.abs(self._propagate(phases)).contiguous()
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
            self.M = self._compute_mixing_layer()  # sigma may have changed
            self._M_key = None
        Log.info(f"Calibration loaded from {path}")

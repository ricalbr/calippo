"""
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

from calippo.models.decomposition import ClementsDecompositionMixin, _COMPLEX_OF
from calippo.tools import get_device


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
    """

    def __init__(
        self,
        n_modes: int,
        calibration_file: str | None = None,
        non_linear: bool = False,
        unbalanced_beam_splitters: bool = False,
        device: str | torch.device | None = None,
        dtype: str | torch.dtype = torch.float64,
        use_sparse_forward: bool | None = None,
        verbose: bool = True,
    ) -> None:
        super().__init__()

        if n_modes % 2 != 0:
            n_modes -= 1
            if verbose:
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

        # Sparse forward configuration: default to dense on CPU (faster at all N)
        # On GPU, sparse saves memory (no dense P×P) and can be faster for N>=12.
        # xtalk density is 7-13% - not sparse enough for scatter_add to beat BLAS GEMM on CPU.
        if use_sparse_forward is None:
            target_device = get_device(device)
            self.use_sparse_forward = (target_device.type == "cuda" and n_modes >= 12)
        else:
            self.use_sparse_forward = use_sparse_forward

        # Register as PyTorch buffers for device compatibility (non-trainable)
        # TODO: make two properties for static_phases_mask and xt_mask
        xt_sign = self._generate_xtalk_sign()
        sp_mask, xt_mask = self._generate_masks()
        self.register_buffer("xtalk_sign", xt_sign, persistent=False)
        self.register_buffer("static_phases_mask", sp_mask)
        self.register_buffer("xtalk_mask", xt_mask)

        # Precompute sparse indices for efficient forward pass
        # xtalk is block-sparse: only xtalk_mask entries are non-zero
        xt_indices = xt_mask.nonzero().T.contiguous()  # (2, nnz)
        self.register_buffer("_xtalk_indices", xt_indices, persistent=False)
        self.register_buffer("_xtalk_nnz", torch.tensor(xt_mask.sum().item(), dtype=torch.long), persistent=False)

        # Phase map sparse indices and precomputed remapped xtalk structure (for Bell architecture)
        phase_map = self._generate_phase_map()
        self.register_buffer("phase_map", phase_map, persistent=False)
        if phase_map is not None:
            pm_indices = phase_map.nonzero().T.contiguous()  # (2, nnz_pm)
            self.register_buffer("_phase_map_indices", pm_indices, persistent=False)
            self.register_buffer(
                "_phase_map_nnz", torch.tensor(phase_map.count_nonzero().item(), dtype=torch.long), persistent=False
            )

            # Precompute effective sparse structure for phase_map @ xtalk_masked
            # For each (k, l) in phase_map and (l, j) in xtalk_mask -> (k, j) in output
            pm_rows, pm_cols = pm_indices
            xt_rows, xt_cols = xt_indices

            # Find matching pairs where pm_cols == xt_rows (i.e., l)
            # This gives output indices (pm_rows, xt_cols) with weights pm_vals
            # We'll compute this mapping once and store for forward pass
            out_rows = []
            out_cols = []
            out_pm_weights = []  # phase_map values for each output entry
            out_xt_src_idx = []  # which xtalk entry (index in xt_indices) this maps to

            # Group xtalk indices by row for fast lookup
            # For each l in pm_cols, find all xtalk entries with row=l
            for k_idx in range(pm_cols.shape[0]):
                l = pm_cols[k_idx].item()
                k = pm_rows[k_idx].item()
                pm_val = phase_map[k, l]

                # Find xtalk entries with row == l
                xt_mask_l = xt_rows == l
                if not xt_mask_l.any():
                    continue
                matching_xt_cols = xt_cols[xt_mask_l]
                matching_xt_indices = xt_mask_l.nonzero().squeeze(-1)

                for m_idx, m in enumerate(matching_xt_indices):
                    j = matching_xt_cols[m_idx].item()
                    out_rows.append(k)
                    out_cols.append(j)
                    out_pm_weights.append(pm_val)
                    out_xt_src_idx.append(m.item())

            if out_rows:
                self.register_buffer("_xtalk_remap_rows", torch.tensor(out_rows, dtype=torch.long), persistent=False)
                self.register_buffer("_xtalk_remap_cols", torch.tensor(out_cols, dtype=torch.long), persistent=False)
                self.register_buffer(
                    "_xtalk_remap_pm_weights", torch.tensor(out_pm_weights, dtype=self.dtype), persistent=False
                )
                self.register_buffer(
                    "_xtalk_remap_xt_src", torch.tensor(out_xt_src_idx, dtype=torch.long), persistent=False
                )
                self.register_buffer(
                    "_xtalk_remap_nnz", torch.tensor(len(out_rows), dtype=torch.long), persistent=False
                )
            else:
                self.register_buffer("_xtalk_remap_rows", torch.empty(0, dtype=torch.long), persistent=False)
                self.register_buffer("_xtalk_remap_cols", torch.empty(0, dtype=torch.long), persistent=False)
                self.register_buffer("_xtalk_remap_pm_weights", torch.empty(0, dtype=self.dtype), persistent=False)
                self.register_buffer("_xtalk_remap_xt_src", torch.empty(0, dtype=torch.long), persistent=False)
                self.register_buffer("_xtalk_remap_nnz", torch.tensor(0, dtype=torch.long), persistent=False)

            # Also precompute phase_map @ sp_active sparse structure
            # sp_active is a vector: out[k] = sum_l pm[k,l] * sp[l]
            sp_out_rows = pm_rows
            sp_out_cols = pm_cols
            sp_pm_weights = phase_map[pm_rows, pm_cols]
            self.register_buffer("_sp_remap_rows", sp_out_rows, persistent=False)
            self.register_buffer("_sp_remap_cols", sp_out_cols, persistent=False)
            self.register_buffer("_sp_remap_pm_weights", sp_pm_weights, persistent=False)
        else:
            # No phase map (Clements) - use direct sparse indices
            self.register_buffer("_xtalk_remap_rows", xt_indices[0], persistent=False)
            self.register_buffer("_xtalk_remap_cols", xt_indices[1], persistent=False)
            self.register_buffer(
                "_xtalk_remap_pm_weights", torch.ones(xt_indices.shape[1], dtype=self.dtype), persistent=False
            )
            self.register_buffer(
                "_xtalk_remap_xt_src", torch.arange(xt_indices.shape[1], dtype=torch.long), persistent=False
            )
            self.register_buffer(
                "_xtalk_remap_nnz", torch.tensor(xt_indices.shape[1], dtype=torch.long), persistent=False
            )

            # sp_active passes through unchanged
            self.register_buffer("_sp_remap_rows", torch.arange(self.n_phases, dtype=torch.long), persistent=False)
            self.register_buffer("_sp_remap_cols", torch.arange(self.n_phases, dtype=torch.long), persistent=False)
            self.register_buffer("_sp_remap_pm_weights", torch.ones(self.n_phases, dtype=self.dtype), persistent=False)

        self._build_mixing_structure()
        self._M_key = None  # cache key of the last mixing-layer build (see _refresh_mixing_layer)

        # Populates xtalk, static phases, nl_factor, and beam splitters angle
        self.calibration_file = calibration_file
        if calibration_file is not None:
            sp, xt, nl, sigma = self.read_calibration(calibration_file)
        else:
            sp = torch.zeros(self.n_phases, dtype=self.dtype)
            xt = torch.eye(self.n_phases, dtype=self.dtype) * self.xtalk_mask.to(self.dtype)
            nl = torch.zeros(self.n_phases, dtype=self.dtype)
            sigma = torch.pi / 4 * torch.ones(self.n_phases // 2, dtype=self.dtype)

        # Register as torch.nn.Parameters to enable training
        self.static_phases = torch.nn.Parameter(sp)
        self.xtalk = torch.nn.Parameter(xt)
        self.nl_factor = torch.nn.Parameter(nl)
        self.sigma = torch.nn.Parameter(sigma, requires_grad=unbalanced_beam_splitters)

        with torch.no_grad():
            self.register_buffer("M", self._compute_mixing_layer(), persistent=False)

        # Move all the parameters and buffers to the selected device
        self.to(get_device(device))  # moves parameters and every registered buffer (masks, M, lookup tables)

        # Output
        if verbose:
            on = lambda flag: "Enabled" if flag else "Disabled"
            rows = [
                ("  Architecture", self.architecture),
                ("  Modes", self.n_modes),
                ("  Phases", f"{self.n_phases} tunable, {self.n_used_phases} used"),
                ("  Calibration", self.calibration_file or "none"),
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
    def _generate_xtalk_sign(self) -> torch.Tensor:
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

    @property
    @abstractmethod
    def architecture(self) -> str:
        """Architecture name: 'Clements' or 'Bell'."""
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
        """Forward pass: compute output amplitude matrix from input currents.

        Converts currents to phases (including cross-talk and non-linear effects),
        applies phase remapping if applicable, propagates through the mesh, and
        returns the absolute value of the unitary matrix (amplitudes).

        Parameters
        ----------
        currents : torch.Tensor
            Input currents in mA. Shape ``(B, P)`` or ``(P,)``.

        Returns
        -------
        torch.Tensor
            Output amplitude matrix ``|U|``. Shape ``(B, N, N)`` or ``(N, N)``.
        """
        if self.use_sparse_forward:
            return self._forward_sparse(currents)

        currents = currents.to(device=self.xtalk.device, dtype=self.xtalk.dtype)

        # Mask gradients to enforce physical parameters and prevent optimizer artifacts.
        sp_active = self.static_phases * self.static_phases_mask  # type: ignore[operator]

        I2 = currents**2
        if self.non_linear:
            I2 = I2 * (1 + (self.nl_factor * self.static_phases_mask) * I2)  # type: ignore[operator]

        # Dense forward (numerically stable and fast for N <= 12)
        xt_active = self.xtalk * self.xtalk_mask
        if self.phase_map is not None:
            xt_active = self.phase_map @ xt_active
            sp_active = self.phase_map @ sp_active
        phases = torch.addmm(sp_active, I2.to(self.device), xt_active.T)

        # update the mixing layer matrix
        if self.unbalanced_beam_splitters:
            self._refresh_mixing_layer()

        U = torch.abs(self._propagate(phases)).contiguous()
        return U

    def _forward_sparse(self, currents):
        """Sparse forward pass (vectorized scatter_add).
        Not auto-enabled: dense is faster on CPU at all N (xtalk density 7-13%).
        Use explicit `use_sparse_forward=True` for GPU memory constraints or future sparse kernels."""
        currents = currents.to(device=self.xtalk.device, dtype=self.xtalk.dtype)

        sp_active = self.static_phases * self.static_phases_mask  # type: ignore[operator]

        I2 = currents**2
        if self.non_linear:
            I2 = I2 * (1 + (self.nl_factor * self.static_phases_mask) * I2)  # type: ignore[operator]

        xt_rows = self._xtalk_remap_rows
        xt_cols = self._xtalk_remap_cols
        xt_pm_weights = self._xtalk_remap_pm_weights
        xt_src = self._xtalk_remap_xt_src

        xt_orig_rows = self._xtalk_indices[0, xt_src]
        xt_orig_vals = self.xtalk[xt_orig_rows, xt_cols]
        xt_vals = xt_pm_weights * xt_orig_vals

        sp_rows = self._sp_remap_rows
        sp_cols = self._sp_remap_cols
        sp_pm_weights = self._sp_remap_pm_weights
        sp_active = self._sparse_mv(sp_rows, sp_cols, sp_pm_weights, sp_active)

        phases = sp_active + self._sparse_addmm(I2, xt_rows, xt_cols, xt_vals)

        if self.unbalanced_beam_splitters:
            self._refresh_mixing_layer()

        U = torch.abs(self._propagate(phases)).contiguous()
        return U

    def _sparse_mv(self, rows, cols, vals, vec):
        """Sparse matrix-vector multiply: out = sparse_matrix @ vec.
        sparse_matrix has entries at (rows[i], cols[i]) with values vals[i]."""
        out = torch.zeros_like(vec)
        out.index_add_(0, rows, vals * vec[cols])
        return out

    def _sparse_addmm(self, batch_mat, rows, cols, vals):
        """Sparse batch matrix multiply: out[b, i] = sum_j batch_mat[b, j] * sparse[i, j].
        sparse has entries at (rows[k], cols[k]) with values vals[k].
        batch_mat: (B, P), rows/cols/vals: (nnz,)
        Returns: (B, P)"""
        B, P = batch_mat.shape
        # Vectorized: out = batch_mat @ sparse.T where sparse has nnz entries
        # Equivalent to: for each k, out[:, rows[k]] += batch_mat[:, cols[k]] * vals[k]
        # We can use index_add_ on the flattened batch*output dimension
        out = torch.zeros(B, P, device=batch_mat.device, dtype=batch_mat.dtype)
        # Flatten: out.view(-1) has shape (B*P,)
        # For each k, we add to out[:, rows[k]] which corresponds to indices rows[k] + b*P for b in 0..B-1
        # Create index tensor: rows[k].repeat(B) + torch.arange(B, device=batch_mat.device) * P
        # But easier: reshape batch_mat to (B, P) and use index_add_ on dim=1
        # For each k: out[:, rows[k]] += batch_mat[:, cols[k]] * vals[k]
        # We can do this in a vectorized way by expanding:
        # - src: (nnz, B) = batch_mat[:, cols] * vals[:, None].T  -> but we want (B, nnz)
        src = batch_mat[:, cols] * vals  # (B, nnz)
        # Use scatter_add on dimension 1 (the P dimension)
        # rows has shape (nnz,) - we need to expand to (B, nnz) for scatter_add
        out.scatter_add_(1, rows.expand(B, -1), src)
        return out

    def _sparse_remap_xtalk(self, pm_rows, pm_cols, pm_vals, xt_rows, xt_cols, xt_vals):
        """Apply phase_map to xtalk: xtalk_eff = phase_map @ xtalk.
        phase_map: (pm_rows, pm_cols) with pm_vals
        xtalk: (xt_rows, xt_cols) with xt_vals
        Returns new xtalk values for the same (xt_rows, xt_cols) pattern but remapped.
        Also sets self._xtalk_remapped_rows for use in _sparse_addmm."""
        # For each xtalk entry (l, j), we need to sum over k where phase_map[k, l] != 0
        # xtalk_eff[k, j] += phase_map[k, l] * xtalk[l, j]
        # This changes the row indices from l to k (where phase_map[k, l] != 0)

        # Build mapping from xtalk row l to phase_map rows k
        # For each l in xt_rows, find all k where pm_cols == l
        unique_l = xt_rows.unique()

        new_rows = []
        new_vals = []

        for l in unique_l:
            l = l.item()
            # Find phase_map entries where col == l
            pm_mask = pm_cols == l
            if not pm_mask.any():
                continue
            k_vals = pm_rows[pm_mask]
            pm_weights = pm_vals[pm_mask]

            # Find xtalk entries with this row
            xt_mask = xt_rows == l
            if not xt_mask.any():
                continue
            j_vals = xt_cols[xt_mask]
            xt_weights = xt_vals[xt_mask]

            # Outer product: for each (k, j): xtalk_eff[k, j] += pm_weight * xt_weight
            for k_idx, k in enumerate(k_vals):
                for j_idx, j in enumerate(j_vals):
                    new_rows.append(k)
                    # We'll need to match with original column structure
                    # Store as (k, j, value)
                    pass

        # This is getting complex - let's use a simpler approach:
        # Since phase_map is a permutation matrix (mostly), we can precompute the remapped indices
        # during __init__ and just use them here.
        raise NotImplementedError("Phase map remapping not yet optimized - use dense fallback")

    # Dense fallback for when phase_map is not None
    def _dense_fallback(self, sp_active, I2):
        xt_active = self.xtalk * self.xtalk_mask
        if self.phase_map is not None:
            xt_active = self.phase_map @ xt_active
            sp_active = self.phase_map @ sp_active
        phases = torch.addmm(sp_active, I2.to(self.device), xt_active.T)
        return phases

    def export_calibration(
        self,
        path: str | pathlib.Path,
        state_dict: dict[str, torch.Tensor] | None = None,
    ) -> pathlib.Path:
        """Save the model's static phases, crosstalk matrix and non-linear factor.

        Parameters
        ----------
        path : str or pathlib.Path
            Output file (parent folders are created).
        state_dict : dict, optional
            Weights to export instead of the model's current ones, e.g. the pipeline's
            ``best_weights``. Must contain ``static_phases``, ``xtalk`` and ``nl_factor``.

        Values are masked the same way ``Mesh.forward`` masks them, so the file holds the
        effective parameters. ``nl_factor`` is always written, which also lets a non-linear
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
        passing ``calibration_file=`` to the constructor. For a linear model (``non_linear=False``)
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

"""
Bell digital twin model for Universal Photonic Processors (UPP).

This module implements the photonic processor digital twin based on the
Bell rectangular mesh architecture, supporting batched optical propagation,
thermal cross-talk sign modeling, and unitary decomposition via Clements phase
remapping.

Classes
-------
Bell
    A photonic processor built according to Bell et al. APL Photonics 6.7
    (2021).
"""

from __future__ import annotations

import torch

from calippo.models.base import Mesh


class Bell(Mesh):
    """A photonic processor built according to the Bell rectangular mesh scheme
    (Bell et al., APL Photonics 6.7, 2021: 070804).

    Supports batched propagation and unitary decomposition with optional
    non-linear thermal phase shifters and unbalanced beam splitters.

    Parameters
    ----------
    n_modes : int
        Number of optical modes (must be even).
    calibration_file : str, optional
        Path to a pickle/torch file containing hardware calibration data.
        If None, an ideal calibration is generated.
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

    @staticmethod
    def _xtalk_sign(n_modes: int, dtype: torch.dtype = torch.int8) -> torch.Tensor:
        """Sign matrix of the thermal cross-talk of a Bell mesh with ``n_modes`` modes.

        Phase shifters are arranged in ``n_modes`` columns (layers), each with
        ``n_modes - 1`` shifter slots:

        * **First and last columns (``c = 0`` and ``c = n_modes - 1``):** only
          even slots (``0, 2, ...``) in column ``0`` and odd slots (``1, 3, ...``)
          in column ``n_modes - 1`` are implemented, each setting the differential
          phase ``phi(m_v) - phi(m_v + 1)`` across an MZI arm pair. An aggressor
          in the same column heats the upper arm ``m_v`` more than the lower arm
          ``m_v + 1`` when ``m_a <= m_v`` (``+1``), and heats the lower arm more
          when attacking from below, i.e. ``m_a > m_v`` (``-1``).
        * **Interior columns (``1 <= c <= n_modes - 2``):** all ``n_modes - 1``
          shifters are active and referenced against the unheated bottom waveguide
          ``n_modes - 1``. The interaction sign is ``+1`` when the aggressor is
          closer to the victim waveguide than to the bottom reference waveguide
          (``2 * m_a <= m_v + N - 1``), and ``-1`` otherwise.

        Parameters
        ----------
        n_modes : int
            Number of optical modes (>= 2).
        dtype : torch.dtype, optional
            Output dtype. Default is torch.int8; use torch.float64/torch.float32
            to multiply directly with the model parameters.

        Returns
        -------
        torch.Tensor, shape (n_modes * (n_modes - 1), n_modes * (n_modes - 1))
            The sign matrix, with the phase ordering of ``bell_shifters``.

        Raises
        ------
        ValueError
            If ``n_modes`` is less than 2 or is not an even integer.
        """
        if n_modes < 2 or n_modes % 2 != 0:
            raise ValueError(f"n_modes must be an even integer >= 2, got {n_modes!r}.")

        N = n_modes
        layer = torch.arange(N).repeat_interleave(N - 1)
        mode = torch.arange(N - 1).repeat(N)

        used = torch.ones((N, N - 1), dtype=torch.bool)
        used[0, 1::2] = False
        used[-1, ::2] = False
        used = used.reshape(-1)

        victim_layer, aggressor_layer = layer[:, None], layer[None, :]
        victim_mode, aggressor_mode = mode[:, None], mode[None, :]

        interacts = (victim_layer == aggressor_layer) & used[:, None] & used[None, :]
        is_edge_col = (victim_layer == 0) | (victim_layer == N - 1)
        closer_to_victim = torch.where(
            is_edge_col,
            aggressor_mode <= victim_mode,
            2 * aggressor_mode <= victim_mode + (N - 1),
        )
        sign = torch.where(closer_to_victim, 1, -1)

        return (interacts * sign).to(dtype)

    @staticmethod
    def compute_crosstalk_matrix(
        n_modes: int,
        xtalk_ampl: float = 0.06,
        decay: float = 0.20,
        dtype: torch.dtype = torch.float64,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Compute Bell mesh cross-talk matrix (initial guess for training).

        Phase shifters are arranged in n_modes columns (layers), each with
        n_modes - 1 shifter slots. The thermal response decays geometrically
        with waveguide distance, referenced to the bottom waveguide. Differential
        MZI contributions are taken on the first and last columns.

        Parameters
        ----------
        n_modes : int
            Number of optical modes (even, >= 2).
        xtalk_ampl : float, optional
            Self-heating current-squared to phase gain on the heater waveguide in rad/mA2.
            Default is 0.06 (simulation.py default).
        decay : float, optional
            Geometric thermal decay factor per waveguide spacing in (0, 1).
            Default is 0.20 (simulation.py default).
        dtype : torch.dtype, optional
            Floating dtype of the output. Default is torch.float64.
        device : torch.device or str, optional
            Device of the output (CPU or CUDA).

        Returns
        -------
        torch.Tensor, shape (n_modes * (n_modes - 1), n_modes * (n_modes - 1))
            The cross-talk matrix; rows and columns of unused shifters are zero
            (mask = X != 0). Sparsity pattern and signs match _xtalk_sign().
        """
        if n_modes < 2 or n_modes % 2 != 0:
            raise ValueError(f"n_modes must be an even integer >= 2, got {n_modes!r}.")

        N = n_modes
        device = torch.device(device) if device is not None else torch.device("cpu")

        # Per-column thermal decay across all N waveguides (rows) for each heater (cols)
        wg = torch.arange(N, device=device, dtype=dtype)
        heaters = torch.arange(N - 1, device=device, dtype=dtype)
        dist = (wg[:, None] - heaters[None, :]).abs()  # (N, N - 1)
        col_response = (xtalk_ampl * (decay**dist)).unsqueeze(0).expand(N, N, N - 1).clone()

        # Subtract the bottom reference waveguide (row N - 1) from every column
        net_col = col_response[:, :-1, :] - col_response[:, -1:, :]  # (N, N - 1, N - 1)

        # Differential MZI contributions on first column (pairs (2k, 2k+1)) and last column (pairs (2k+1, 2k+2))
        net_col[0, :-1:2, :] -= net_col[0, 1::2, :]
        net_col[0, 1::2, :] = 0.0
        net_col[0, :, 1::2] = 0.0

        net_col[-1, 1::2, :] -= net_col[-1, 2::2, :]
        net_col[-1, ::2, :] = 0.0
        net_col[-1, :, ::2] = 0.0

        return torch.block_diag(*net_col.unbind(0))

    @staticmethod
    def make_remap(n_modes: int, dtype: torch.dtype = torch.int64) -> torch.Tensor:
        """Generate the remapping matrix for the Clements -> Bell/Walmsley
        phase ordering, fully generalized for any even n_modes >= 2.

        Parameters
        ----------
        n_modes : int
            Number of optical modes (must be even).
        dtype : torch.dtype, optional
            Output dtype. Default is torch.int64.

        Returns
        -------
        torch.Tensor
            Integer remapping tensor with shape (n_phases, n_phases), where
            n_phases = n_modes * (n_modes - 1).

        Raises
        ------
        ValueError
            If ``n_modes`` is less than 2 or is not an even integer.
        """
        if n_modes < 2 or n_modes % 2 != 0:
            raise ValueError(f"n_modes must be an even integer >= 2, got {n_modes!r}.")

        N = n_modes * (n_modes - 1)
        remap = torch.zeros((N, N), dtype=dtype)

        # Direct mapping of the first triangular block (diagonal)
        T = n_modes * (n_modes - 1) // 2
        for k in range(T):
            remap[2 * k, k] = 1

        # Last triangular / cross-talk blocks generation based on n_modes pattern
        n_last = (n_modes - 1) * (n_modes - 2) // 2
        col = N - n_last

        groups = []
        for group in range(n_modes - 2):
            row0 = n_modes - 1 + group * (n_modes - 1)

            if group % 2 == 0:
                lengths = list(range(1, n_modes, 2))
            else:
                lengths = list(range(2, n_modes, 2))

            current_group = []
            for length in lengths:
                current_group.append((col, length))
                col += 1

            if group > 0:
                previous_group = groups[-1]
                if group % 2 == 1:
                    for previous_col, previous_length in previous_group[1:]:
                        length = previous_length - 1
                        if length > 0:
                            remap[row0 : row0 + length, previous_col] -= 1
                else:
                    for previous_col, previous_length in previous_group:
                        length = previous_length - 1
                        if length > 0:
                            remap[row0 : row0 + length, previous_col] -= 1

            for current_col, length in current_group:
                remap[row0 : row0 + length, current_col] += 1

            groups.append(current_group)

        return remap

    @property
    def n_mixing_layers(self) -> int:
        return self.n_modes + 1  # Number of mixing layers (EXCLUDING the phase blocks)

    @property
    def architecture(self) -> str:
        return "Bell"

    def _build_mixing_structure(self) -> None:
        """Precompute constant lookup buffers used by ``_compute_mixing_layer`` and
        ``phases_from_U``:

        - ``_mix_const`` / ``_mix_index`` (via ``super()``): flattened representation of the ``N`` column
          coupler patterns and scatter indices for the beam-splitter entries.
        - ``_remap_matrix``: constant ``(n_phases, n_phases)`` matrix ``A`` mapping
          Clements phases ``phases_C`` to Bell phases ``phases_B = phases_C @ A.T``.
        """
        super()._build_mixing_structure()

        remap_matrix = torch.as_tensor(self.make_remap(self.n_modes), dtype=self.dtype)
        self.register_buffer("_remap_matrix", remap_matrix, persistent=False)

    def _compute_mixing_layer(self) -> torch.Tensor:
        """Generate the static mixing layers (directional couplers) for the Bell
        architecture from the coupler angles ``self.sigma``. Phase shift layers
        are excluded.

        Denoting by ``C[0], ..., C[N - 1]`` the ``N`` alternating column coupler
        layers (``V1`` on even columns, ``V2`` on odd columns), the ``N + 1`` Bell
        mixing layers are formed by merging consecutive couplers::

            M[0]   = C[0]
            M[c]   = C[c] @ C[c - 1]   for c = 1, ..., N - 1
            M[N]   = C[N - 1]

        Returns
        -------
        torch.Tensor
            Tensor of mixing matrices ``M`` of shape ``(n_modes + 1, n_modes, n_modes)``.
        """
        C = self._compute_column_couplers()
        return torch.cat([C[:1], torch.bmm(C[1:], C[:-1]), C[-1:]], dim=0)

    def _propagate(self, phases: torch.Tensor, M: torch.Tensor | None = None) -> torch.Tensor:
        """Propagate light through the Bell mesh given phases of shape ``(B, n_phases)``,
        returning a ``(B, N, N)`` view.

        All ``N`` phase screens are built in a single vectorized step, and the batch
        dimension is folded into the columns of ``U`` of shape ``(N, B, N)`` so each
        layer reduces to an elementwise row scaling followed by a single ``(N, N) @ (N, B*N)``
        GEMM.
        """
        B = phases.shape[0]
        N = self.n_modes

        layer_phases = phases.view(B, N, N - 1)
        E = torch.complex(torch.cos(layer_phases), torch.sin(layer_phases))
        ones = torch.ones((B, N, 1), dtype=self.cdtype, device=phases.device)
        screens = torch.cat([E, ones], dim=2).permute(1, 2, 0).unbind(0)

        M_used = M if M is not None else self.M
        Ms = M_used.unbind(0)

        # First mixing layer acts on the identity: (diag(d_0) @ M_0)[i, j] = d_0[i] * M_0[i, j]
        U = Ms[0].unsqueeze(1) * screens[0].unsqueeze(2)
        U = torch.mm(Ms[1], U.reshape(N, B * N)).view(N, B, N)
        for ii in range(1, N):
            U = U * screens[ii].unsqueeze(2)
            U = torch.mm(Ms[ii + 1], U.reshape(N, B * N)).view(N, B, N)

        return U.permute(1, 0, 2)

    def phases_from_U(
        self,
        U_target: torch.Tensor,
        target_infidelity: float = 1e-6,
        verbose: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """Decompose a target unitary matrix into the phases of the Bell mesh.

        Computes the Clements phases via analytical decomposition (accounting for
        beam-splitter splitting angles ``self.sigma``) and maps them onto the Bell
        phase ordering via ``phases_B = A @ phases_C``. The resulting unitary adheres
        to ``U_target`` up to input and output diagonal phase terms.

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
            Tensor of phases in ``[0, 2π)`` matching the Bell mesh configuration.
            Shape ``(n_phases,)`` or ``(B, n_phases)``.

        Raises
        ------
        ValueError
            If the last two dimensions of ``U_target`` do not match ``(n_modes, n_modes)``.
        """
        # Input validation
        if U_target.shape[-2:] != (self.n_modes, self.n_modes):
            raise ValueError(
                f"Dimension mismatch: expected last two dimensions to be ({self.n_modes}, {self.n_modes}), "
                f"found {U_target.shape[-2:]}."
            )

        phases_c = self._clements_phases_from_U(
            U_target=U_target,
            target_infidelity=target_infidelity,
            verbose=verbose,
        )
        return torch.remainder(phases_c @ self._remap_matrix.T, 2 * torch.pi)


if __name__ == "__main__":

    import pathlib
    import time
    import traceback

    import torch

    import matplotlib.pyplot as plt

    from calippo.tools import fidelity, get_haar_unitary, make_real_border

    # Test compute_crosstalk_matrix
    print("Testing Bell.compute_crosstalk_matrix...".center(60, '='))
    for n_modes in [6, 12, 24]:
        xt = Bell.compute_crosstalk_matrix(n_modes=n_modes, xtalk_ampl=0.06, decay=0.20)
        sign = Bell._xtalk_sign(n_modes, dtype=torch.float64)
        mask = sign != 0
        # Check computed xtalk is a subset of mask (no false positives)
        assert ((xt != 0) & ~mask).sum() == 0, f"False positive non-zeros for N={n_modes}"
        # Check signs match where both are non-zero
        both_nz = (xt != 0) & mask
        if both_nz.any():
            assert torch.allclose(torch.sign(xt[both_nz]), sign[both_nz].to(xt.dtype)), f"Sign mismatch for N={n_modes}"
        # Check diagonal is positive where mask allows
        diag_mask = mask.diagonal()
        assert torch.all(xt.diagonal()[diag_mask] > 0), f"Diagonal not positive for N={n_modes}"
        print(
            f"  N={n_modes}: shape={xt.shape}, xt_nnz={(xt!=0).sum().item()}, mask_nnz={mask.sum().item()}, diag_mean={xt.diagonal()[diag_mask].mean():.6f}"
        )
    print("Bell.compute_crosstalk_matrix tests PASSED".center(60, '='))
    print()

    processor = None

    try:
        n = 12
        batch_size = 10000
        dtype = torch.float32
        plot = True
        cal_file = (
            pathlib.Path(__file__).resolve().parents[3] / f"data/synthetic_calibrations/bell_{n}modes_random_cal.pkl"
        )

        # Initialize the processor activating the non-linear model
        processor = Bell(
            n_modes=n,
            calibration_file=str(cal_file),
            non_linear=True,
            unbalanced_beam_splitters=True,
            dtype=dtype,
        )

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

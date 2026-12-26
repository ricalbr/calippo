"""
Clements digital twin model for Universal Photonic Processors (UPP).

This module implements the photonic processor digital twin based on the
Clements rectangular mesh architecture, supporting batched optical propagation,
thermal cross-talk sign modeling, and analytical unitary decomposition.

Classes
-------
Clements
    A photonic processor built according to Clements et al. Optica 3.12
    (2016): 1460-1465.
"""

from __future__ import annotations

import torch

from calippo.models.base import Mesh


class Clements(Mesh):
    """A photonic processor built according to the Clements rectangular mesh scheme
    (Clements et al., Optica 3.12, 2016: 1460-1465).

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
        """Sign matrix of the thermal cross-talk of a Clements mesh with ``n_modes`` modes.

        Entry [i, j] is the sign of the phase change induced on shifter i (the victim) by the power dissipated in
        shifter j (the aggressor): +1, -1, or 0 when the two do not interact. The matrix is organized in quadrants
        (n = number of shifters / 2)::

            [ internal <- internal |        0             ]   top    (victims: internal shifters)
            [ external <- internal | external <- external ]   bottom (victims: external shifters)

        Which shifters interact
            * Internal victim: only the internal shifters of its own layer.
            * External victim: every shifter (internal or external) between its own layer and the layer where its
              light path, followed backwards, would hit the bottom waveguide. The path moves one waveguide down every
              two layers, so it reaches the bottom waveguide at layer ``victim.layer - 2 * (n_modes - 1 - victim.mode)``.
              The search stops at layer 2, where the unused input phase shifters sit.
            * Unused input shifters interact with nothing.

        Sign of an interaction
            A shifter heats the waveguides around it. The victim's phase is set by the heat on its own light path,
            so the aggressor counts as "+" when it lies on, or above, that path, and as "-" when it lies below.
            The path of an MZI shifter is traced backwards to the aggressor's layer, where it sits at waveguide
            ``victim.mode + (victim.layer - aggressor.layer) / 2``. Hence::

                sign = +1  if  aggressor.mode <= victim.mode + (victim.layer - aggressor.layer) / 2
                       -1  otherwise

            For aggressors in the victim's own layer this reduces to "+" for the shifter itself and for the ones
            below it, "-" for the ones above it.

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
            The sign matrix, with the phase ordering of ``clements_shifters``.

        Raises
        ------
        ValueError
            If ``n_modes`` is less than 2 or is not an even integer.
        """
        if n_modes < 2 or n_modes % 2 != 0:
            raise ValueError(f"n_modes must be an even integer >= 2, got {n_modes!r}.")

        # The first two columns of external phase shifters (N - 1 shifters in total) only set the phases of the input
        # modes: they do not affect the measured intensities, so they are not part of the cross-talk model.
        unused_external_cols = 2

        pairs = [(col, m) for col in range(n_modes) for m in range(col % 2, n_modes - 1, 2)]
        n = len(pairs)

        col, mode_idx = zip(*pairs)  # column and mode index of each MZI
        layer = torch.tensor([2 * c + 1 for c in col] + [2 * c for c in col])
        mode = torch.tensor(list(mode_idx) * 2)
        is_internal = torch.tensor([True] * n + [False] * n)
        used = torch.tensor([True] * n + [c >= unused_external_cols for c in col])

        # Rows are victims, columns are aggressors.
        victim_layer, aggressor_layer = layer[:, None], layer[None, :]
        victim_mode, aggressor_mode = mode[:, None], mode[None, :]

        # Who interacts with whom
        last_unused_layer = 2 * (unused_external_cols - 1)
        victim_to_bottom_layer = layer - 2 * (n_modes - 1 - mode)  # backward path from victim to bottom waveguide layer
        reach = torch.clamp(victim_to_bottom_layer, min=last_unused_layer)[:, None]  # earliest layer a victim feels

        internal_victim = is_internal[:, None] & is_internal[None, :] & (victim_layer == aggressor_layer)
        external_victim = ~is_internal[:, None] & (reach <= aggressor_layer) & (aggressor_layer <= victim_layer)
        interacts = (internal_victim | external_victim) & used[:, None] & used[None, :]

        # sign of the interaction (doubled to stay in integers: the path may sit between two waveguides)
        on_or_above_path = 2 * aggressor_mode <= 2 * victim_mode + (victim_layer - aggressor_layer)
        sign = torch.where(on_or_above_path, 1, -1)

        return (interacts * sign).to(dtype)

    @staticmethod
    def compute_crosstalk_matrix(
        n_modes: int,
        xtalk_ampl: float = 0.06,
        decay: float = 0.20,
        col_decay: float | None = None,
        dtype: torch.dtype = torch.float64,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Compute Clements mesh cross-talk matrix (initial guess for training).

        Same shape, shifter ordering and sign convention as _xtalk_sign(n_modes):
        entry [i, j] is the phase change induced on shifter i (the victim) by the
        power dissipated in shifter j (the aggressor). The non-zero pattern and
        the signs are identical to the sign matrix; this function only adds the magnitudes.

        Magnitude of a thermal interaction:
            The aggressor heats the waveguides around it, so its effect on the victim
            decays with its distance to the victim's light path. The path is traced
            backwards to the aggressor's layer (the remapping used for the signs),
            where it sits at waveguide victim.mode + (victim.layer - aggressor.layer) / 2:

                |X[i, j]| = diag * decay ** d_y * col_decay ** d_col

                d_y   = |aggressor.mode - path position|            waveguide pitches
                d_col = (victim.layer - aggressor.layer) / 2         columns upstream

            so the self term is diag, an aggressor on the path one column upstream
            (or half a pitch off it one layer upstream) gives diag * decay, and
            neighbours in the same layer (2 waveguides apart) give diag * decay**2.

        Parameters
        ----------
        n_modes : int
            Number of optical modes (even, >= 2).
        xtalk_ampl : float, optional
            Self term of a shifter (phase per unit power). Default: 0.06 (simulation.py default).
        decay : float, optional
            Drop factor per waveguide pitch. Default 0.20 (simulation.py default).
        col_decay : float, optional
            Drop factor per column along the light path. Defaults to decay.
        dtype : torch.dtype, optional
            Floating dtype of the output. Default is torch.float64.
        device : torch.device or str, optional
            Device of the output (CPU or CUDA).

        Returns
        -------
        torch.Tensor, shape (n_modes * (n_modes - 1), n_modes * (n_modes - 1))
            The cross-talk matrix; rows and columns of unused shifters are zero.
        """
        if n_modes < 2 or n_modes % 2 != 0:
            raise ValueError(f"n_modes must be an even integer >= 2, got {n_modes!r}.")
        col_decay = decay if col_decay is None else col_decay
        unused_external_cols = 2  # the first two columns of external shifters only set the input phases
        device = torch.device(device) if device is not None else torch.device("cpu")

        pairs = [(c, m) for c in range(n_modes) for m in range(c % 2, n_modes - 1, 2)]
        n = len(pairs)
        col, mode_idx = zip(*pairs)  # column and mode index of each MZI
        layer = torch.tensor([2 * c + 1 for c in col] + [2 * c for c in col], device=device)
        mode = torch.tensor(list(mode_idx) * 2, device=device)
        is_internal = torch.tensor([True] * n + [False] * n, device=device)
        used = torch.tensor([True] * n + [c >= unused_external_cols for c in col], device=device)

        # rows are victims, columns are aggressors
        victim_layer, aggressor_layer = layer[:, None], layer[None, :]
        victim_mode, aggressor_mode = mode[:, None], mode[None, :]

        # who interacts with whom (as in the sign matrix)
        reach = torch.clamp(layer - 2 * (n_modes - 1 - mode), min=2 * (unused_external_cols - 1))[:, None]
        internal_victim = is_internal[:, None] & is_internal[None, :] & (victim_layer == aggressor_layer)
        external_victim = ~is_internal[:, None] & (reach <= aggressor_layer) & (aggressor_layer <= victim_layer)
        interacts = (internal_victim | external_victim) & used[:, None] & used[None, :]

        # victim's light path at the aggressor's layer (doubled waveguide index, stays in integers): sign and distance
        path = 2 * victim_mode + (victim_layer - aggressor_layer)
        sign = torch.where(2 * aggressor_mode <= path, 1.0, -1.0).to(dtype)
        d_y = (2 * aggressor_mode - path).abs().to(dtype) / 2
        d_col = (victim_layer - aggressor_layer).to(dtype) / 2

        return interacts * sign * (xtalk_ampl * decay**d_y * col_decay**d_col)

    @property
    def n_mixing_layers(self) -> int:
        return 2 * self.n_modes  # Number of mixing layers (EXCLUDING the phase blocks)

    @property
    def architecture(self) -> str:
        return "Clements"

    def _generate_phase_map(self) -> torch.Tensor:
        """Constant matrix ``R`` of shape ``(n_phases, n_phases)`` implementing the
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
        """Precompute constant lookup buffers used by ``_compute_mixing_layer`` and ``_propagate``:

        - ``_mix_const`` / ``_mix_index`` (via ``super()``): flattened representation of the ``N`` unique
          mixing-layer patterns and scatter indices for the beam-splitter entries.
        - ``_phase_pos``: flat ``(layer * N + mode)`` position of each phase in the
          stacked per-layer phase screens.
        """
        super()._build_mixing_structure()

        N, P = self.n_modes, self.n_phases
        n_layers = self.n_mixing_layers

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

        self.register_buffer("_phase_pos", phase_pos, persistent=False)

    def _compute_mixing_layer(self) -> torch.Tensor:
        """Generate the static mixing layers (directional couplers) for the Clements
        architecture using precomputed scatter indices. Phase shift layers are excluded.

        Returns
        -------
        torch.Tensor
            Tensor of mixing matrices ``M`` of shape ``(2 * n_modes, n_modes, n_modes)``.
        """
        N = self.n_modes
        M_pat = self._compute_column_couplers()
        # Each MZI uses the same splitting matrix twice; expand avoids duplicating storage.
        return M_pat.unsqueeze(1).expand(N, 2, N, N).reshape(2 * N, N, N)

    def _propagate(self, phases: torch.Tensor, M: torch.Tensor | None = None) -> torch.Tensor:
        """Propagate light through the mesh given remapped phases of shape ``(B, n_phases)``,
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
        M_used = M if M is not None else self.M
        Ms = M_used[::2].unbind(0)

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
        """Decompose a target unitary matrix into the phases of the Clements mesh.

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

        return self._clements_phases_from_U(
            U_target=U_target,
            target_infidelity=target_infidelity,
            verbose=verbose,
        )


if __name__ == "__main__":

    import pathlib
    import time
    import traceback

    import torch

    import matplotlib.pyplot as plt

    from calippo.tools import fidelity, get_haar_unitary, make_real_border

    # Test compute_crosstalk_matrix
    print("Testing Clements.compute_crosstalk_matrix...".center(60, '='))
    for n_modes in [6, 12, 24]:
        xt = Clements.compute_crosstalk_matrix(n_modes=n_modes, xtalk_ampl=0.06, decay=0.20)
        sign = Clements._xtalk_sign(n_modes, dtype=torch.float64)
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
    print("Clements.compute_crosstalk_matrix tests PASSED".center(60, '='))
    print()

    processor = None

    try:
        n = 24
        batch_size = 1000
        dtype = torch.float32
        plot = True
        cal_file = (
            pathlib.Path(__file__).resolve().parents[3]
            / f"data/synthetic_calibrations/clements_{n}modes_random_cal.pkl"
        )

        # Initialize the processor activating the non-linear model
        processor = Clements(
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

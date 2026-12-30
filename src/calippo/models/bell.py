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
    redundant : bool, optional
        False (default): ``N(N-1)`` heaters, none on the last waveguide, and those that the mesh does not need are off.
        True: a heater on every waveguide of every column, ``N^2``, all with a current. Currents are in the order of the
        columns, and in each column from the top waveguide down.
    """

    @staticmethod
    def _xtalk_sign(n_modes: int, dtype: torch.dtype = torch.int8, redundant: bool = False) -> torch.Tensor:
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
        redundant : bool, optional
            If True there is also a heater on the last waveguide, and the heaters that are not victims of any other
            (that one, and half of the first and last column) are aggressors, with the same signs as the others.

        Returns
        -------
        torch.Tensor, shape (n_phases, n_phases)
            The sign matrix, with the phase ordering of ``bell_shifters``.

        Raises
        ------
        ValueError
            If ``n_modes`` is less than 2 or is not an even integer.
        """
        if n_modes < 2 or n_modes % 2 != 0:
            raise ValueError(f"n_modes must be an even integer >= 2, got {n_modes!r}.")

        N = n_modes
        width = N if redundant else N - 1  # heaters in a column
        layer = torch.arange(N).repeat_interleave(width)
        mode = torch.arange(width).repeat(N)

        used = torch.ones((N, width), dtype=torch.bool)
        used[0, 1::2] = False
        used[-1, ::2] = False
        used[:, N - 1 :] = False
        used = used.reshape(-1)
        heats = used | redundant

        victim_layer, aggressor_layer = layer[:, None], layer[None, :]
        victim_mode, aggressor_mode = mode[:, None], mode[None, :]

        interacts = (victim_layer == aggressor_layer) & used[:, None] & heats[None, :]
        is_edge_col = (victim_layer == 0) | (victim_layer == N - 1)
        closer_to_victim = torch.where(
            is_edge_col,
            aggressor_mode <= victim_mode,
            2 * aggressor_mode <= victim_mode + (N - 1),
        )
        sign = torch.where(closer_to_victim, 1, -1)

        return (interacts * sign).to(dtype)

    @staticmethod
    def light_paths(n_modes: int, redundant: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One layer per column. The lower arm is the bottom waveguide, or the next one in the first and last column."""
        N = n_modes
        width = N if redundant else N - 1  # heaters in a column
        layer = torch.arange(N).repeat_interleave(width)
        mode = torch.arange(width).repeat(N)
        is_edge_col = (layer == 0) | (layer == N - 1)
        used = (~is_edge_col | (mode % 2 == layer % 2)) & (mode < N - 1)

        paths = torch.zeros(2, N * width, N, dtype=torch.long)
        shifter = torch.arange(N * width)
        paths[0, shifter, layer] = mode
        paths[1, shifter, layer] = torch.where(used, torch.where(is_edge_col, mode + 1, N - 1), mode)
        return layer, mode, paths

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
    def architecture(self) -> str:
        return "Bell"

    def _build_lookup_tables(self) -> None:
        super()._build_lookup_tables()
        N = self.n_modes
        remap = self.make_remap(N).to(self.dtype)  # Bell phases = Clements phases @ remap.T
        if self.redundant:  # no phase for the heater on the last waveguide: a row of zeros after each column
            remap = torch.nn.functional.pad(remap.view(N, N - 1, -1), (0, 0, 0, 1)).flatten(0, 1)
        self.register_buffer("_remap_matrix", remap, persistent=False)

    def _layer_phases(self, phases: torch.Tensor) -> torch.Tensor:
        """``N`` screens. The last mode of each has no phase shifter, unless the chip is redundant."""
        B, N = phases.shape[0], self.n_modes
        screens = phases.view(B, N, -1)
        if not self.redundant:
            screens = torch.cat([screens, phases.new_zeros(B, N, 1)], dim=2)
        return screens.permute(1, 2, 0)

    def _mixing_layers(self) -> torch.Tensor:
        """Between two screens there are two columns of couplers ``C``: ``C[0], C[1] @ C[0], ..., C[N - 1]``."""
        C = self._column_couplers()
        return torch.cat([C[:1], torch.bmm(C[1:], C[:-1]), C[-1:]], dim=0)

    def phases_from_U(
        self, U_target: torch.Tensor, target_infidelity: float = 1e-6, verbose: bool = False
    ) -> torch.Tensor:
        """Phases in [0, 2pi) that give ``U_target``, up to phases at the inputs and outputs: the Clements ones, remapped
        with ``make_remap``. Same arguments as ``ClementsDecompositionMixin.phases_from_U``."""
        phases = super().phases_from_U(U_target, target_infidelity, verbose)
        return torch.remainder(phases @ self._remap_matrix.T, 2 * torch.pi)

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
    def _xtalk_sign(n_modes: int, dtype: torch.dtype = torch.int8, redundant: bool = False) -> torch.Tensor:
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
            If ``n_modes`` is less than 2 or is not an even integer, or if ``redundant`` is True (only Bell has it).
        """
        if n_modes < 2 or n_modes % 2 != 0:
            raise ValueError(f"n_modes must be an even integer >= 2, got {n_modes!r}.")
        if redundant:
            raise ValueError("redundant=True is only for Bell chips.")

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
    def light_paths(n_modes: int, redundant: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Two layers per column of MZIs, external phase shifters first.

        A phase common to the two arms of an MZI goes through it unchanged, and one MZI needs only the difference between
        its inputs. So the phases that are not under a phase shifter move towards the output until an external one: its
        two arms, followed backwards, go down one waveguide per column, always two waveguides apart. They end at the
        second column of MZIs (what comes before only sets input phases) or when both are on the bottom waveguide.
        ``redundant`` is only for Bell: ``_xtalk_sign`` refuses it.
        """
        N = n_modes
        col, mode = torch.tensor([(col, m) for col in range(N) for m in range(col % 2, N - 1, 2)]).repeat(2, 1).T
        is_external = torch.arange(len(col)) >= len(col) // 2
        layer = 2 * col + ~is_external

        layers = torch.arange(2 * N)
        back = col.unsqueeze(1) - layers // 2  # columns between each phase shifter and each layer
        own = layers == layer.unsqueeze(1)
        seen = torch.where(is_external.unsqueeze(1), (back > 0) & (layers >= 3) | own & (col.unsqueeze(1) >= 2), own)
        upper = torch.where(own, mode.unsqueeze(1), mode.unsqueeze(1) + back - 1)
        lower = torch.where(own, mode.unsqueeze(1) + 1, mode.unsqueeze(1) + back + 1)
        return layer, mode, torch.stack([upper, lower]).clamp_(max=N - 1) * seen

    @property
    def architecture(self) -> str:
        return "Clements"

    def _build_lookup_tables(self) -> None:
        """Adds the external-phase remapping and the position of each phase in the screens to the tables of ``Mesh``."""
        super()._build_lookup_tables()
        N, P = self.n_modes, self.n_phases

        # phases of the heaters = phases of the decomposition @ phase_map.T
        phase_map = torch.eye(P, dtype=self.dtype)
        offset, delta = P // 2, N // 2 - 1
        for k, i in enumerate(range(offset + N // 2, offset + N - 1)):
            for j in range(1, 2 * k + 2):
                phase_map[i + j * delta] += phase_map[i]
        self.register_buffer("phase_map", phase_map, persistent=False)

        # Each column of MZIs has a screen of external phases, then one of internal phases: flat (screen, mode) position
        internal = [(2 * col + 1) * N + mode for col in range(N) for mode in range(col % 2, N - 1, 2)]
        external = [position - N for position in internal]
        self.register_buffer("_phase_pos", torch.tensor(internal + external), persistent=False)

    def _remap_external_phases(self, phases: torch.Tensor) -> torch.Tensor:
        return phases @ self.phase_map.T

    def _layer_phases(self, phases: torch.Tensor) -> torch.Tensor:
        """``2 * N`` screens."""
        B, N = phases.shape[0], self.n_modes
        return phases.new_zeros(2 * N * N, B).index_copy(0, self._phase_pos, phases.T).view(2 * N, N, B)

    def _mixing_layers(self) -> torch.Tensor:
        """The light meets a phase screen first (identity), then each column of couplers twice, once per screen."""
        couplers = self._column_couplers()
        no_mixing = torch.eye(self.n_modes, dtype=couplers.dtype, device=couplers.device).unsqueeze(0)
        return torch.cat([no_mixing, couplers.repeat_interleave(2, dim=0)])

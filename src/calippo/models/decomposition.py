"""
Analytical unitary decomposition for Universal Photonic Processors (UPP).

This module provides 2x2 Mach-Zehnder Interferometer (MZI) matrix primitives
and batched analytical Clements decomposition routines used to factorize target
unitary matrices into mesh phase configurations.

Classes
-------
MZIOp
    Dataclass representing a single batched MZI operation in the rectangular
    mesh.
ClementsDecompositionMixin
    Mixin providing 2x2 MZI primitives and batched Clements unitary
    decomposition methods.
"""

from __future__ import annotations

import dataclasses

import torch

# Real dtype -> matching complex dtype
_COMPLEX_OF = {torch.float32: torch.complex64, torch.float64: torch.complex128}


@dataclasses.dataclass
class MZIOp:
    """One batched MZI operation.

    Attributes
    ----------
    index : int
        Index of the MZI in the rectangular mesh (column-wise, MZI0 is the top-left one).
    m, n : int
        Column indices of the 2x2 block (m = n-1).
    theta : torch.Tensor, shape (B,)
        Internal (splitting) phase.
    phi : torch.Tensor, shape (B,)
        External phase.
    sigma : torch.Tensor, shape (B,)
        Splitting ratio of the beam splitters. Default is balanced operation, sigma = pi/4.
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


class ClementsDecompositionMixin:
    """Mixin providing 2x2 MZI matrix primitives and batched analytical Clements
    unitary decomposition for photonic mesh models.
    """

    @staticmethod
    def _mzi_2x2(
        theta: torch.Tensor,
        phi: torch.Tensor,
        sigma: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the four non-trivial complex entries ``(t00, t01, t10, t11)`` of a 2x2 MZI block.

        Parameters
        ----------
        theta : torch.Tensor
            Internal phase angles.
        phi : torch.Tensor
            External phase angles.
        sigma : torch.Tensor
            Beam splitter angle.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            The four complex entries of the 2x2 MZI block.
        """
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

        The non-trivial 2x2 block at column/row indices ``(m, n)`` is defined by::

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
        t00, t01, t10, t11 = ClementsDecompositionMixin._mzi_2x2(theta, phi, sigma)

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
        """Compute the conjugate transpose of an MZI matrix batch.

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
        t00, t01, t10, t11 = ClementsDecompositionMixin._mzi_2x2(theta, phi, sigma)

        T_dag = torch.zeros((B, N, N), dtype=dtype, device=theta.device)
        T_dag.diagonal(dim1=-2, dim2=-1).fill_(1.0)
        T_dag[:, m, m] = t00.conj()
        T_dag[:, m, n] = t10.conj()
        T_dag[:, n, m] = t01.conj()
        T_dag[:, n, n] = t11.conj()
        return T_dag

    @staticmethod
    def _phases_null_right(
        row: int, col: int, W: torch.Tensor, sigma: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Solve for ``(theta, phi)`` such that ``(W @ T^†)[row, col] = 0``.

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
    def _phases_null_left(
        row: int, col: int, W: torch.Tensor, sigma: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Solve for ``(theta, phi)`` such that ``(T @ W)[row + 1, col] = 0``.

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
        """Convert a left MZI op into an equivalent right MZI op by solving for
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
        """Batched Clements decomposition of a unitary matrix batch.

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

    def _clements_phases_from_U(
        self,
        U_target: torch.Tensor,
        target_infidelity: float = 1e-6,
        verbose: bool = False,
    ) -> torch.Tensor:
        """Compute canonical Clements phases in ``[0, 2π)`` from a target unitary matrix.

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
            Tensor of phases in ``[0, 2π)`` matching the Clements mesh configuration.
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

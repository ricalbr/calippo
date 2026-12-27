"""
Utilities and helpers for UPP calibration/operation.

This module provides utility functions for measuring and processing unitaries
on a Universal Photonic Processor (UPP), including Sinkhorn normalization,
fidelity metrics, random unitary generation, and other utilities.
PyTorch tensor-based implementation supporting batched operations.
"""

from __future__ import annotations

import math
import pathlib
import pickle
from typing import Any

import torch


def get_device(device: str | torch.device | None = None) -> torch.device:
    """Select the compute device.

    Parameters
    ----------
    device : str or torch.device, optional
        Requested device (e.g. "cpu", "cuda", "cuda:1"). If None, CUDA is used
        when available, otherwise the CPU. If CUDA is explicitly requested but
        not available, a message is printed and the CPU is used instead.

    Returns
    -------
    torch.device
        The selected device.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available: falling back to CPU.")
        device = torch.device("cpu")
    return device


def save_pickle(path: str | pathlib.Path, data: Any) -> pathlib.Path:
    """Write ``data`` to a pickle file, creating its folder if needed. Returns the path."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def sinkhorn(
    U: torch.Tensor, tol: float = 1e-6, max_iter: int = 1000
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize a (batch of) positive tensors using the Sinkhorn–Knopp algorithm.

    The algorithm iteratively rescales the rows and columns of each tensor
    to make it approximately doubly stochastic (rows and columns sum to 1).
    It returns both the normalized tensor and the diagonal correction
    factors such that:

        U = D_out @ U_norm @ D_in

    Parameters
    ----------
    U : torch.Tensor, shape (N, N) or (B, N, N)
        Input tensor or batch of tensors with strictly positive entries.
    tol : float, optional
        Convergence tolerance. Default is 1e-6.
    max_iter : int, optional
        Maximum number of iterations allowed. Default is 1000.

    Returns
    -------
    U_norm : torch.Tensor
        Normalized tensor (or batch), approximately doubly stochastic.
    D_in : torch.Tensor
        Right diagonal scaling factors.
    D_out : torch.Tensor
        Left diagonal scaling factors.
    """

    W = U.to(U.dtype, copy=True)
    B, N, _ = W.shape

    # accumulated scalings: U_norm = diag(row_acc) @ U @ diag(col_acc)
    row_acc = torch.ones(B, N, dtype=W.dtype, device=W.device)
    col_acc = torch.ones(B, N, dtype=W.dtype, device=W.device)

    converged = False
    for _ in range(max_iter):
        # column sums -> (B, N)
        t_col = 1.0 / W.sum(dim=1)
        W = W * t_col.unsqueeze(1)
        col_acc *= t_col

        # rows sums -> (B, N)
        t_row = 1.0 / W.sum(dim=2)
        W = W * t_row.unsqueeze(2)
        row_acc *= t_row

        # rows are exact after the row step; check column residual only.
        err = (1.0 - W.sum(dim=1)).abs().amax()  # single host sync
        if err.item() < tol:
            converged = True
            break

    if not converged:
        print(f"[WARNING] Sinkhorn did not converge within {max_iter} iterations.")

    W = W.to(U.dtype)
    D_out = (1.0 / row_acc).to(U.dtype)
    D_in = (1.0 / col_acc).to(U.dtype)

    return W, D_in, D_out


def amplitude_fidelity(U_target: torch.Tensor, U_exp: torch.Tensor) -> torch.Tensor:
    """Calculate the amplitude fidelity between two complex tensors.

    This metric evaluates the similarity between the magnitudes of the
    tensor elements, ignoring phase differences. It is useful when only
    power measurements are available. Supports single (N, N) or batch
    (B, N, N) tensors.

    Parameters
    ----------
    U_target : torch.Tensor, shape (N, N) or (B, N, N)
        The ideal or target unitary tensor (or batch of tensors).
    U_exp : torch.Tensor, shape (N, N) or (B, N, N)
        The experimental or measured tensor (or batch of tensors).

    Returns
    -------
    torch.Tensor
        Amplitude fidelity values between 0 and 1 (scalar or tensor of shape (B,)).
    """
    return fidelity(torch.abs(U_target), torch.abs(U_exp))


def fidelity(U_target: torch.Tensor, U_exp: torch.Tensor) -> torch.Tensor:
    """Calculate the fidelity between two complex unitary tensors.

    The fidelity is defined as the normalized absolute trace of the
    overlap between the target and experimental tensors:

        F = |Tr(U_target^H @ U_exp)| / N.

    This metric is sensitive to relative phases but invariant to a
    global phase shift. Supports both single (N, N) and batch (B, N, N)
    tensors.

    Parameters
    ----------
    U_target : torch.Tensor, shape (N, N) or (B, N, N)
        The ideal or target unitary tensor (or batch of tensors).
    U_exp : torch.Tensor, shape (N, N) or (B, N, N)
        The experimental or measured tensor (or batch of tensors).

    Returns
    -------
    torch.Tensor
        Fidelity values between 0 and 1 (scalar or tensor of shape (B,)).
    """
    # Check dimension to guarantee vectorial shape
    N = U_target.shape[-1]

    # Calculate overlap using trace of (U_target^H @ U_exp)
    overlap = torch.sum(U_target.conj() * U_exp, dim=(-2, -1))

    # Calculate fidelity
    fid = torch.abs(overlap) / N

    return fid


def make_real_border(U: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Make a unitary tensor or batch of tensors "real-bordered".

    Calculates the diagonal unitaries D_left and D_right such that
    R = D_left @ U @ D_right has entirely real elements on its first row
    and first column. The elements of the first row and first column
    of the input tensor U must be non-vanishing.

    Parameters
    ----------
    U : torch.Tensor, shape (N, N) or (B, N, N)
        The input unitary tensor (or batch) to be modified.

    Returns
    -------
    R : torch.Tensor
        The real-bordered unitary tensor (or batch).
    D_left : torch.Tensor
        The left diagonal unitary correction tensor (or batch).
    D_right : torch.Tensor
        The right diagonal unitary correction tensor (or batch).
    """

    # Right phases from the first row: multiplies columns.
    ph_right = U[:, 0, :] / U[:, 0, :].abs().clamp_min(torch.finfo(U.real.dtype).tiny)
    U1 = U * ph_right.conj().unsqueeze(1)

    # Left phases from the first column of U1: multiplies rows.
    ph_left = U1[:, :, 0] / U1[:, :, 0].abs().clamp_min(torch.finfo(U.real.dtype).tiny)
    R = U1 * ph_left.conj().unsqueeze(2)

    # Factors satisfying U = D_left @ R @ D_right.
    D_left = torch.diag_embed(ph_left)
    D_right = torch.diag_embed(ph_right)

    return R, D_left, D_right


def get_haar_unitary(
    size: int,
    batch_size: int = 1,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float64,
    seed: int | None = None,
) -> torch.Tensor:
    """Generate a batch of Haar-distributed unitary tensors using QR decomposition.

    This avoids Python loops by leveraging PyTorch's vectorized QR.

    Parameters
    ----------
    size : int
        The dimension N of the NxN unitary tensor.
    batch_size : int, optional
        The number of tensors to generate. Defaults to 1.
    device : torch.device, optional
        The device to initialize the tensors on.
    dtype : torch.dtype, optional
        The data type (real) used for the unitary. Default is torch.float64.
    seed : int, optional
        The seed for the generation of random Haar matrices.
        Default seed is None, no seed is applied, the unitaries change at each function call.

    Returns
    -------
    torch.Tensor
        A complex NxN Haar-random unitary tensor (shape (N, N) if batch_size=1,
        or shape (B, N, N) if batch_size > 1).
    """
    device = get_device(device)

    gen = torch.Generator(device=device)
    if seed is None:
        gen.seed()
    else:
        gen.manual_seed(seed)

    # Complex Ginibre matrix: real and imaginary parts ~ N(0, 1/2).
    re, im = torch.randn(2, batch_size, size, size, generator=gen, dtype=dtype, device=device)
    X = torch.complex(re, im) / math.sqrt(2)

    Q, R = torch.linalg.qr(X)

    # Fix the column phases using diag(R) so the distribution is Haar.
    d = torch.diagonal(R, dim1=-2, dim2=-1)
    return Q * (d / d.abs()).unsqueeze(-2)

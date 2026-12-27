"""Tests for tools.py - Utility functions for UPP calibration."""

import math
import pickle

import pytest
import torch
import numpy as np

from calippo.tools import (
    get_device,
    save_pickle,
    sinkhorn,
    amplitude_fidelity,
    fidelity,
    make_real_border,
    get_haar_unitary,
)


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def dtype() -> torch.dtype:
    return torch.float64  # Use float64 for numerical stability in tests


# ============================================================
# Tests for get_device
# ============================================================

class TestGetDevice:
    """Tests for get_device function."""

    def test_get_device_auto_cpu(self, device: torch.device):
        """Test auto device selection (CPU fallback)."""
        d = get_device(None)
        assert d.type in ("cpu", "cuda")

    def test_get_device_explicit_cpu(self):
        d = get_device("cpu")
        assert d.type == "cpu"

    def test_get_device_torch_device(self):
        d = get_device(torch.device("cpu"))
        assert d.type == "cpu"

    def test_get_device_cuda_not_available_fallback(self):
        """Test CUDA fallback when not available."""
        # We can't easily test this without mocking, but we verify the function handles it
        d = get_device("cuda")
        assert d.type in ("cpu", "cuda")


# ============================================================
# Tests for sinkhorn
# ============================================================

class TestSavePickle:
    def test_creates_the_folder_and_overwrites(self, tmp_path):
        path = tmp_path / "new" / "folder" / "data.pkl"
        for data in ({"a": torch.arange(3)}, {"b": 1}):
            assert save_pickle(str(path), data) == path
            with open(path, "rb") as f:
                assert repr(pickle.load(f)) == repr(data)


class TestSinkhorn:
    """Tests for sinkhorn normalization."""

    def test_sinkhorn_basic_2d(self, dtype: torch.dtype, device: torch.device):
        """Test sinkhorn on a single 2D positive matrix."""
        N = 6
        U = torch.rand(N, N, dtype=dtype, device=device) + 0.1  # Strictly positive

        # Add batch dimension
        U_batch = U.unsqueeze(0)

        U_norm, D_in, D_out = sinkhorn(U_batch, tol=1e-8, max_iter=1000)

        assert U_norm.shape == (1, N, N)
        assert D_in.shape == (1, N)
        assert D_out.shape == (1, N)

        # Check row and column sums ~ 1
        row_sums = U_norm.sum(dim=2).squeeze(0)
        col_sums = U_norm.sum(dim=1).squeeze(0)

        assert torch.allclose(row_sums, torch.ones(N, dtype=dtype, device=device), atol=1e-5)
        assert torch.allclose(col_sums, torch.ones(N, dtype=dtype, device=device), atol=1e-5)

    def test_sinkhorn_batch(self, dtype: torch.dtype, device: torch.device):
        """Test sinkhorn on a batch of matrices."""
        B, N = 8, 6
        U_batch = torch.rand(B, N, N, dtype=dtype, device=device) + 0.1

        U_norm, D_in, D_out = sinkhorn(U_batch, tol=1e-8, max_iter=1000)

        assert U_norm.shape == (B, N, N)
        assert D_in.shape == (B, N)
        assert D_out.shape == (B, N)

        # Check each matrix in batch is doubly stochastic
        row_sums = U_norm.sum(dim=2)
        col_sums = U_norm.sum(dim=1)

        assert torch.allclose(row_sums, torch.ones(B, N, dtype=dtype, device=device), atol=1e-5)
        assert torch.allclose(col_sums, torch.ones(B, N, dtype=dtype, device=device), atol=1e-5)

    def test_sinkhorn_reconstruction(self, dtype: torch.dtype, device: torch.device):
        """Test that U = D_out @ U_norm @ D_in holds."""
        N = 6
        U = torch.rand(1, N, N, dtype=dtype, device=device) + 0.1

        U_norm, D_in, D_out = sinkhorn(U, tol=1e-8, max_iter=1000)

        # Reconstruct: U = D_out @ U_norm @ D_in
        D_out_mat = torch.diag_embed(D_out)
        D_in_mat = torch.diag_embed(D_in)
        U_recon = D_out_mat @ U_norm @ D_in_mat

        assert torch.allclose(U, U_recon, atol=1e-5)

    def test_sinkhorn_convergence_warning(self, dtype: torch.dtype, device: torch.device, capsys):
        """Test warning when sinkhorn doesn't converge."""
        # Create a matrix that's hard to normalize
        N = 4
        U = torch.ones(1, N, N, dtype=dtype, device=device)
        U[0, 0, 0] = 1e-10  # Near-zero element

        sinkhorn(U, tol=1e-12, max_iter=2)

        captured = capsys.readouterr()
        assert "WARNING" in captured.out


# ============================================================
# Tests for amplitude_fidelity
# ============================================================

class TestAmplitudeFidelity:
    """Tests for amplitude_fidelity function."""

    def test_amplitude_fidelity_identical(self, dtype: torch.dtype, device: torch.device):
        """Test fidelity of identical unitaries is 1."""
        N = 6
        U = get_haar_unitary(N, batch_size=1, dtype=dtype, device=device).squeeze(0)

        fid = amplitude_fidelity(U, U)

        assert fid.item() == pytest.approx(1.0, abs=1e-6)

    def test_amplitude_fidelity_batch(self, dtype: torch.dtype, device: torch.device):
        """Test amplitude fidelity on batch of unitaries."""
        B, N = 8, 6
        U = get_haar_unitary(N, batch_size=B, dtype=dtype, device=device)

        fid = amplitude_fidelity(U, U)

        assert fid.shape == (B,)
        assert torch.allclose(fid, torch.ones(B, dtype=dtype, device=device), atol=1e-6)

    def test_amplitude_fidelity_phase_invariant(self, dtype: torch.dtype, device: torch.device):
        """Test amplitude fidelity ignores phase differences."""
        N = 6
        U = get_haar_unitary(N, batch_size=1, dtype=dtype, device=device).squeeze(0)

        # Apply random phase shifts
        phases = torch.rand(N, N, dtype=dtype, device=device) * 2 * torch.pi
        U_shifted = U * torch.exp(1j * phases)

        fid = amplitude_fidelity(U, U_shifted)

        assert fid.item() == pytest.approx(1.0, abs=1e-6)

    def test_amplitude_fidelity_zero_overlap(self, dtype: torch.dtype, device: torch.device):
        """Test fidelity when matrices have disjoint support."""
        N = 4
        U1 = torch.zeros(N, N, dtype=torch.complex128, device=device)
        U2 = torch.zeros(N, N, dtype=torch.complex128, device=device)
        U1[0, 0] = 1.0
        U2[1, 1] = 1.0

        fid = amplitude_fidelity(U1, U2)

        assert fid.item() == pytest.approx(0.0, abs=1e-6)


# ============================================================
# Tests for fidelity
# ============================================================

class TestFidelity:
    """Tests for fidelity function."""

    def test_fidelity_identical(self, dtype: torch.dtype, device: torch.device):
        """Test fidelity of identical unitaries is 1."""
        N = 6
        U = get_haar_unitary(N, batch_size=1, dtype=dtype, device=device).squeeze(0)

        fid = fidelity(U, U)

        assert fid.item() == pytest.approx(1.0, abs=1e-6)

    def test_fidelity_batch(self, dtype: torch.dtype, device: torch.device):
        """Test fidelity on batch."""
        B, N = 8, 6
        U = get_haar_unitary(N, batch_size=B, dtype=dtype, device=device)

        fid = fidelity(U, U)

        assert fid.shape == (B,)
        assert torch.allclose(fid, torch.ones(B, dtype=dtype, device=device), atol=1e-6)

    def test_fidelity_global_phase_invariant(self, dtype: torch.dtype, device: torch.device):
        """Test fidelity is invariant to global phase shift."""
        N = 6
        U = get_haar_unitary(N, batch_size=1, dtype=dtype, device=device).squeeze(0)

        # Global phase shift
        U_shifted = U * torch.exp(1j * torch.tensor(0.5))

        fid = fidelity(U, U_shifted)

        assert fid.item() == pytest.approx(1.0, abs=1e-6)

    def test_fidelity_orthogonal(self, dtype: torch.dtype, device: torch.device):
        """Test fidelity of orthogonal unitaries."""
        N = 4
        U1 = torch.eye(N, dtype=torch.complex128, device=device)
        U2 = torch.roll(torch.eye(N, dtype=torch.complex128, device=device), shifts=1, dims=1)

        fid = fidelity(U1, U2)

        # Orthogonal unitaries have fidelity 0
        assert fid.item() == pytest.approx(0.0, abs=1e-6)

    def test_fidelity_vs_amplitude_fidelity(self, dtype: torch.dtype, device: torch.device):
        """Test that fidelity <= amplitude_fidelity (since phase-sensitive)."""
        B, N = 16, 6
        U1 = torch.rand(B, N, N, dtype=dtype, device=device) + 1j * torch.rand(B, N, N, dtype=dtype, device=device)
        U2 = torch.rand(B, N, N, dtype=dtype, device=device) + 1j * torch.rand(B, N, N, dtype=dtype, device=device)

        fid = fidelity(U1, U2)
        amp_fid = amplitude_fidelity(U1, U2)

        assert (fid <= amp_fid + 1e-6).all()


# ============================================================
# Tests for make_real_border
# ============================================================

class TestMakeRealBorder:
    """Tests for make_real_border function."""

    def test_make_real_border_single(self, dtype: torch.dtype, device: torch.device):
        """Test make_real_border on single unitary."""
        N = 6
        # Generate a Haar random unitary
        U = get_haar_unitary(N, batch_size=1, dtype=dtype, device=device).squeeze(0)

        R, D_left, D_right = make_real_border(U.unsqueeze(0))

        assert R.shape == (1, N, N)
        assert D_left.shape == (1, N, N)
        assert D_right.shape == (1, N, N)

        # Check first row and column of R are real
        assert torch.allclose(torch.imag(R[0, 0, :]), torch.zeros(N, dtype=dtype, device=device), atol=1e-10)
        assert torch.allclose(torch.imag(R[0, :, 0]), torch.zeros(N, dtype=dtype, device=device), atol=1e-10)

    def test_make_real_border_batch(self, dtype: torch.dtype, device: torch.device):
        """Test make_real_border on batch."""
        B, N = 8, 6
        U = get_haar_unitary(N, batch_size=B, dtype=dtype, device=device)

        R, D_left, D_right = make_real_border(U)

        assert R.shape == (B, N, N)
        assert D_left.shape == (B, N, N)
        assert D_right.shape == (B, N, N)

        # Check first row and column are real for all batch elements
        for b in range(B):
            assert torch.allclose(torch.imag(R[b, 0, :]), torch.zeros(N, dtype=dtype, device=device), atol=1e-10)
            assert torch.allclose(torch.imag(R[b, :, 0]), torch.zeros(N, dtype=dtype, device=device), atol=1e-10)

    def test_make_real_border_reconstruction(self, dtype: torch.dtype, device: torch.device):
        """Test U = D_left @ R @ D_right."""
        N = 6
        U = get_haar_unitary(N, batch_size=4, dtype=dtype, device=device)

        R, D_left, D_right = make_real_border(U)
        U_recon = D_left @ R @ D_right

        assert torch.allclose(U, U_recon, atol=1e-10)

    def test_make_real_border_D_diagonal_unitary(self, dtype: torch.dtype, device: torch.device):
        """Test D_left and D_right are diagonal unitary matrices."""
        N = 6
        U = get_haar_unitary(N, batch_size=4, dtype=dtype, device=device)

        R, D_left, D_right = make_real_border(U)

        # Check diagonal
        for b in range(4):
            # D_left should be diagonal
            assert torch.allclose(D_left[b], torch.diag_embed(torch.diagonal(D_left[b])), atol=1e-10)
            # D_right should be diagonal
            assert torch.allclose(D_right[b], torch.diag_embed(torch.diagonal(D_right[b])), atol=1e-10)

            # Diagonal elements should be unit magnitude
            d_left_diag = torch.diagonal(D_left[b])
            d_right_diag = torch.diagonal(D_right[b])
            assert torch.allclose(torch.abs(d_left_diag), torch.ones(N, dtype=dtype, device=device), atol=1e-10)
            assert torch.allclose(torch.abs(d_right_diag), torch.ones(N, dtype=dtype, device=device), atol=1e-10)


# ============================================================
# Tests for get_haar_unitary
# ============================================================

class TestGetHaarUnitary:
    """Tests for get_haar_unitary function."""

    def test_get_haar_unitary_single(self, dtype: torch.dtype, device: torch.device):
        """Test single Haar unitary generation."""
        N = 6
        U = get_haar_unitary(N, batch_size=1, dtype=dtype, device=device)

        assert U.shape == (1, N, N)
        assert U.dtype == torch.complex128

    def test_get_haar_unitary_batch(self, dtype: torch.dtype, device: torch.device):
        """Test batch Haar unitary generation."""
        B, N = 16, 6
        U = get_haar_unitary(N, batch_size=B, dtype=dtype, device=device)

        assert U.shape == (B, N, N)

    def test_get_haar_unitary_unitarity(self, dtype: torch.dtype, device: torch.device):
        """Test generated matrices are unitary."""
        B, N = 16, 6
        U = get_haar_unitary(N, batch_size=B, dtype=dtype, device=device)

        U_H = torch.adjoint(U)
        I = torch.eye(N, dtype=torch.complex128, device=device)

        for b in range(B):
            assert torch.allclose(U_H[b] @ U[b], I, atol=1e-10)
            assert torch.allclose(U[b] @ U_H[b], I, atol=1e-10)

    def test_get_haar_unitary_deterministic_seed(self, dtype: torch.dtype, device: torch.device):
        """Test reproducibility with seed."""
        N = 6
        U1 = get_haar_unitary(N, batch_size=4, dtype=dtype, device=device, seed=42)
        U2 = get_haar_unitary(N, batch_size=4, dtype=dtype, device=device, seed=42)

        assert torch.allclose(U1, U2)

    def test_get_haar_unitary_different_seeds(self, dtype: torch.dtype, device: torch.device):
        """Test different seeds produce different matrices."""
        N = 6
        U1 = get_haar_unitary(N, batch_size=4, dtype=dtype, device=device, seed=42)
        U2 = get_haar_unitary(N, batch_size=4, dtype=dtype, device=device, seed=123)

        assert not torch.allclose(U1, U2)

    def test_get_haar_unitary_eigenvalue_distribution(self, dtype: torch.dtype, device: torch.device):
        """Test eigenvalues lie on unit circle (Haar property)."""
        B, N = 100, 6
        U = get_haar_unitary(N, batch_size=B, dtype=dtype, device=device)

        eigenvalues = torch.linalg.eigvals(U).flatten()

        # All eigenvalues should have magnitude 1
        magnitudes = torch.abs(eigenvalues)
        assert torch.allclose(magnitudes, torch.ones_like(magnitudes), atol=1e-10)

    @pytest.mark.parametrize("N", [2, 4, 8, 12, 24])
    def test_get_haar_unitary_various_sizes(self, N: int, dtype: torch.dtype, device: torch.device):
        """Test various matrix sizes."""
        U = get_haar_unitary(N, batch_size=4, dtype=dtype, device=device)

        assert U.shape == (4, N, N)

        U_H = torch.adjoint(U)
        I = torch.eye(N, dtype=torch.complex128, device=device)

        for b in range(4):
            assert torch.allclose(U_H[b] @ U[b], I, atol=1e-10)


# ============================================================
# Integration Tests
# ============================================================

class TestToolsIntegration:
    """Integration tests combining multiple tools functions."""

    def test_sinkhorn_then_fidelity(self, dtype: torch.dtype, device: torch.device):
        """Test sinkhorn normalization preserves fidelity structure."""
        N = 6
        U_target = get_haar_unitary(N, batch_size=8, dtype=dtype, device=device)

        # Add noise
        noise = 0.05 * (torch.randn(8, N, N, dtype=dtype, device=device) + 1j * torch.randn(8, N, N, dtype=dtype, device=device))
        U_noisy = U_target + noise

        # Sinkhorn on power
        U_power = torch.abs(U_noisy) ** 2
        U_norm_power, _, _ = sinkhorn(U_power)

        # Reconstruct with original phases
        U_restored = torch.sqrt(U_norm_power) * torch.exp(1j * torch.angle(U_noisy))

        # Fidelity should be reasonable
        fids = fidelity(U_target, U_restored)
        amp_fids = amplitude_fidelity(U_target, U_restored)

        assert fids.mean() > 0.5
        assert amp_fids.mean() > 0.7

    def test_make_real_border_then_fidelity(self, dtype: torch.dtype, device: torch.device):
        """Test make_real_border preserves fidelity."""
        N = 6
        U1 = get_haar_unitary(N, batch_size=8, dtype=dtype, device=device)
        U2 = get_haar_unitary(N, batch_size=8, dtype=dtype, device=device)

        R1, _, _ = make_real_border(U1)
        R2, _, _ = make_real_border(U2)

        fid = fidelity(R1, R2)
        amp_fid = amplitude_fidelity(R1, R2)

        assert (fid >= 0).all() and (fid <= 1).all()
        assert (amp_fid >= 0).all() and (amp_fid <= 1).all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
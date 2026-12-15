
import time

import torch


# ---------------------------------------------------------------------------
# Sign matrix (same logic as the model's _xtalk_sign, as a module-level function)
# ---------------------------------------------------------------------------
def xtalk_sign(n_modes: int, dtype: torch.dtype = torch.int8) -> torch.Tensor:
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


# ---------------------------------------------------------------------------
# Block-wise implementation
# ---------------------------------------------------------------------------
def extract_sign_blocks(sign: torch.Tensor, n_modes: int, dtype: torch.dtype) -> torch.Tensor:
    """Return the N diagonal blocks of `sign` as a tensor of shape (N, N-1, N-1)."""
    N = n_modes
    b = N - 1
    idx = torch.arange(N, device=sign.device)
    return sign.reshape(N, b, N, b)[idx, :, idx, :].to(dtype)


def xtalk_abs_mul_(xtalk: torch.Tensor, sign_blocks: torch.Tensor, n_modes: int) -> None:
    """In-place equivalent of `xtalk.abs_().mul_(sign)`, touching only diagonal blocks.

    Requires `xtalk` to be contiguous and zero off the diagonal blocks.
    """
    N = n_modes
    b = N - 1
    idx = torch.arange(N, device=xtalk.device)
    v = xtalk.view(N, b, N, b)
    v[idx, :, idx, :] = v[idx, :, idx, :].abs() * sign_blocks


class XtalkSignCache:
    """Builds the sign matrix and its diagonal blocks once per (n_modes, dtype)."""

    def __init__(self) -> None:
        self._cache: dict[tuple[int, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def get(self, n_modes: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (n_modes, dtype)
        if key not in self._cache:
            sign = xtalk_sign(n_modes, dtype=dtype)
            self._cache[key] = (sign, extract_sign_blocks(sign, n_modes, dtype))
        return self._cache[key]


# ---------------------------------------------------------------------------
# Test data and verification
# ---------------------------------------------------------------------------
def make_random_xtalk(sign: torch.Tensor, dtype: torch.dtype, seed: int = 0) -> torch.Tensor:
    """Random cross-talk with exactly the support of the sign matrix (block-diagonal, masked)."""
    gen = torch.Generator().manual_seed(seed)
    support = (sign != 0).to(dtype)
    values = torch.randn(sign.shape, generator=gen, dtype=dtype)
    return (values * support).contiguous()


def verify(n_modes: int, dtype: torch.dtype) -> None:
    cache = XtalkSignCache()
    sign, sign_blocks = cache.get(n_modes, dtype)
    x = make_random_xtalk(sign, dtype)

    # Reference: the original dense line, applied to a copy
    reference = x.clone()
    reference.abs_().mul_(sign.to(dtype))

    # Block-wise version applied to another copy
    blockwise = x.clone()
    xtalk_abs_mul_(blockwise, sign_blocks, n_modes)

    assert torch.allclose(reference, blockwise), f"mismatch for N={n_modes}, dtype={dtype}"
    assert torch.count_nonzero(blockwise) == torch.count_nonzero(reference)


def benchmark(n_modes: int, dtype: torch.dtype, repeats: int = 100) -> tuple[float, float]:
    cache = XtalkSignCache()
    sign, sign_blocks = cache.get(n_modes, dtype)
    base = make_random_xtalk(sign, dtype)

    def time_op(fn) -> float:
        for _ in range(5):  # warm-up
            fn()
        start = time.perf_counter()
        for _ in range(repeats):
            fn()
        return (time.perf_counter() - start) / repeats

    x_dense = base.clone()
    sign_dtype = sign.to(dtype)

    def dense_op():
        x_dense.copy_(base)
        x_dense.abs_().mul_(sign_dtype)

    x_block = base.clone()

    def block_op():
        x_block.copy_(base)
        xtalk_abs_mul_(x_block, sign_blocks, n_modes)

    return time_op(dense_op), time_op(block_op)


def main() -> None:
    torch.manual_seed(0)

    # 1. Structure check
    N = 4
    sign = xtalk_sign(N, dtype=torch.float32)
    print(f"Matrix size for N={N}: {sign.shape}, nonzeros: {int((sign != 0).sum())}")
    off_block_nonzero = sign.clone()
    b = N - 1
    for c in range(N):
        off_block_nonzero[c * b:(c + 1) * b, c * b:(c + 1) * b] = 0
    print(f"Nonzeros outside diagonal blocks: {int((off_block_nonzero != 0).sum())}")

    # 2. Correctness across sizes and dtypes
    for n_modes in (2, 4, 8, 16, 24, 32, 48):
        for dtype in (torch.float32, torch.float64):
            verify(n_modes, dtype)
    print("Correctness: all configurations match the dense reference.")

    # 3. Timing
    print(f"\n{'N':>4} {'dtype':>8} {'dense (ms)':>12} {'blockwise (ms)':>16} {'speedup':>9}")
    for n_modes in (8, 16, 32, 48):
        for dtype in (torch.float32, torch.float64):
            t_dense, t_block = benchmark(n_modes, dtype)
            print(
                f"{n_modes:>4} {str(dtype).replace('torch.', ''):>8} "
                f"{t_dense * 1e3:>12.3f} {t_block * 1e3:>16.3f} {t_dense / t_block:>8.2f}x"
            )

    # 4. Invalid input is rejected
    try:
        xtalk_sign(5)
    except ValueError as err:
        print(f"\nExpected error for odd N: {err}")


if __name__ == "__main__":
    main()

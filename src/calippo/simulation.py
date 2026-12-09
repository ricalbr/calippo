"""
Synthetic data and calibration generator for Universal Photonic Processors (UPP).

This module provides utilities to generate randomized hardware calibrations
and current configurations for digital twin models, enabling synthetic dataset
creation to benchmark and validate UPP calibration pipelines.

Functions
---------
generate_random_calibration
    Generate random static phases, cross-talk matrix, non-linear factors, and
    beam splitter angles for a given mesh architecture.
generate_random_currents
    Generate random current vectors or batches for a mesh architecture.
generate_synthetic_dataset
    Generate synthetic calibration and dataset for a given number of modes.
generate_all_synthetic_datasets
    Generate synthetic calibration and datasets for multiple mode counts.
"""

from __future__ import annotations

import pathlib
import pickle
import time

import torch

from calippo.models.base import Mesh
from calippo.train_logger import Log


def generate_random_calibration(
    model: Mesh,
    xtalk_ampl: float,
    decay_factor: float = 0.5,
    static_phases_ampl: float = 2 * torch.pi,
    noise: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a physical random calibration for simulation purposes.

    Each heater induces phase shifts along its column decaying geometrically as
    ``xtalk_ampl * decay_factor ** |r - m_a|``, referenced to the bottom waveguide
    ``r = n_modes - 1``. Differential MZI contributions are then taken on the
    first and last columns, and element-wise relative noise is applied.

    Parameters
    ----------
    model : Mesh
        Photonic processor mesh instance defining geometry, device, and dtype.
    xtalk_ampl : float
        Self-heating current-squared to phase gain on the heater waveguide in rad/mA2.
    decay_factor : float, optional
        Geometric thermal decay factor per waveguide spacing in ``(0, 1)``.
        Default is 0.5.
    static_phases_ampl : float, optional
        Amplitude for initial random static phase distribution in rad.
        Default is ``2 * torch.pi``.
    noise : float, optional
        Maximum relative noise fraction applied to each non-zero element of the
        cross-talk matrix (uniformly in ``[-noise, +noise]``). Default is 0.05.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        - static_phases (rad)
        - xtalk matrix (rad/mA2)
        - non_linear factor (rad/mA4)
        - MZI splitting ratio angle (rad)
    """
    device = model.device
    dtype = model.dtype
    N = model.n_modes
    P = model.n_phases

    static_phases = (torch.rand(P, device=device, dtype=dtype) * static_phases_ampl) % (2 * torch.pi)

    # Per-column thermal decay across all N waveguides (rows) for each heater (cols)
    wg = torch.arange(N, device=device, dtype=dtype)
    heaters = torch.arange(N - 1, device=device, dtype=dtype)
    dist = (wg[:, None] - heaters[None, :]).abs()  # (N, N - 1)
    col_response = (xtalk_ampl * (decay_factor**dist)).unsqueeze(0).expand(N, N, N - 1).clone()

    # Subtract the bottom reference waveguide (row N - 1) from every column
    net_col = col_response[:, :-1, :] - col_response[:, -1:, :]  # (N, N - 1, N - 1)

    # Differential MZI contributions on first column (pairs (2k, 2k+1)) and last column (pairs (2k+1, 2k+2))
    net_col[0, :-1:2, :] -= net_col[0, 1::2, :]
    net_col[0, 1::2, :] = 0.0
    net_col[0, :, 1::2] = 0.0

    net_col[-1, 1::2, :] -= net_col[-1, 2::2, :]
    net_col[-1, ::2, :] = 0.0
    net_col[-1, :, ::2] = 0.0

    xtalk = torch.block_diag(*net_col.unbind(0))  # (P, P)

    # Add relative noise up to `noise` fraction of each element
    if noise > 0.0:
        rel_noise = (2.0 * torch.rand_like(xtalk) - 1.0) * noise
        xtalk = xtalk * (1.0 + rel_noise)

    # Generate non-linear factor
    if model.non_linear:
        nl_factor = torch.full((P,), (xtalk_ampl * noise) / (2 * torch.pi), dtype=dtype, device=device)
    else:
        nl_factor = torch.zeros(P, dtype=dtype, device=device)

    # Generate MZI splitting ratio angle
    sigma = torch.pi / 4 * torch.ones(P // 2, dtype=dtype, device=device)

    if model.unbalanced_beam_splitters:
        sigma += 0.0125 * torch.pi * (torch.rand(P // 2, device=device, dtype=dtype) - 0.5)

    return static_phases, xtalk, nl_factor, sigma


def generate_random_currents(model: Mesh, current_ampl: float, batch_size: int | None = None) -> torch.Tensor:
    """Generate random currents in mA. Supports single vectors or batches.

    Parameters
    ----------
    model : Mesh
        Photonic processor mesh instance defining phase count, device, and dtype.
    current_ampl : float
        Maximum current amplitude in mA.
    batch_size : int, optional
        If provided, generates a batch of shape (batch_size, n_phases).

    Returns
    -------
    torch.Tensor
        Tensor of randomized currents in mA.
    """
    if batch_size is None:
        return torch.sqrt(torch.rand(model.n_phases, device=model.device, dtype=model.dtype)) * current_ampl
    return torch.sqrt(torch.rand(batch_size, model.n_phases, device=model.device, dtype=model.dtype)) * current_ampl


def _count_trainable_params(model: Mesh) -> int:
    """Count total trainable parameters in the model.

    Parameters
    ----------
    model : Mesh
        Photonic processor mesh instance.

    Returns
    -------
    int
        Total number of trainable parameters.
    """
    count = 0
    # static_phases: only used (masked) phases are trainable
    count += int(model.static_phases_mask.sum().item())  # type: ignore[attr-defined]
    # xtalk: all non-zero elements in the mask
    count += int(model.xtalk_mask.sum().item())  # type: ignore[attr-defined]
    # nl_factor: used phases when non_linear
    if model.non_linear:
        count += int(model.static_phases_mask.sum().item())  # type: ignore[attr-defined]
    # sigma: half the phases when unbalanced
    if model.unbalanced_beam_splitters:
        count += model.n_phases // 2
    return count


def generate_synthetic_dataset(
    n_modes: int,
    num_samples: int | None = None,
    samples_per_param: float = 1.25,
    xtalk_ampl: float = 0.06,
    decay_factor: float = 0.2,
    noise: float = 0.05,
    dtype: torch.dtype = torch.float32,
    arch: str = "bell",
    seed: int | None = None,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Generate synthetic calibration and dataset for a given number of modes.

    Parameters
    ----------
    n_modes : int
        Number of optical modes.
    num_samples : int, optional
        Number of samples to generate. If None (default), computed as
        ``samples_per_param * total_trainable_params`` where total_trainable_params
        includes static_phases (used), all non-zero xtalk elements, nl_factor (if enabled),
        and sigma (if unbalanced BS enabled).
    samples_per_param : float, optional
        Multiplier for number of free parameters to determine sample count.
        Default is 1.25 (mid-range of 1-1.5x).
    xtalk_ampl : float, optional
        Cross-talk amplitude parameter. Default is 0.06.
    decay_factor : float, optional
        Thermal decay factor. Default is 0.2.
    noise : float, optional
        Noise fraction. Default is 0.05.
    dtype : torch.dtype, optional
        Data type for tensors. Default is torch.float32.
    arch : str, optional
        Architecture type ("bell" or "clements"). Default is "bell".
    seed : int, optional
        Random seed for reproducibility. Default is None.

    Returns
    -------
    tuple[pathlib.Path, pathlib.Path]
        Paths to the calibration file and dataset file.
    """
    if seed is not None:
        torch.manual_seed(seed)

    import math

    from calippo.models import Bell, Clements
    from calippo.tools import amplitude_fidelity

    mesh = Bell if arch.lower() == "bell" else Clements

    # Create a temporary model to count parameters
    temp_model = mesh(
        n_modes=n_modes,
        non_linear=True,
        unbalanced_beam_splitters=True,
        dtype=dtype,
    )
    total_params = _count_trainable_params(temp_model)
    del temp_model

    if num_samples is None:
        num_samples = int(total_params * samples_per_param)
        # Round up to nearest 1000
        num_samples = ((num_samples + 999) // 1000) * 1000
    Log.info(
        f"N={n_modes}: total trainable params = {total_params}, samples = {num_samples} ({samples_per_param}x rounded up to 1k)"
    )

    current_ampl = math.sqrt(2 * torch.pi / xtalk_ampl)

    root_dir = pathlib.Path(__file__).resolve().parents[2]
    cal_dir = root_dir / "data" / "synthetic_calibrations" / f"{arch.upper()}{n_modes}"
    data_dir = root_dir / "data" / "synthetic_datasets" / f"{arch.upper()}{n_modes}"
    cal_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Instantiate ground-truth processor and ideal reference processor
    gt_processor = mesh(
        n_modes=n_modes,
        non_linear=True,
        unbalanced_beam_splitters=True,
        dtype=dtype,
    )
    ideal_processor = mesh(
        n_modes=n_modes,
        non_linear=True,
        unbalanced_beam_splitters=True,
        dtype=dtype,
    )
    with torch.no_grad():
        ideal_processor.xtalk.mul_(xtalk_ampl)

    # 2. Generate, export, and load random ground-truth calibration
    sp, xt, nl, sigma = generate_random_calibration(
        gt_processor,
        xtalk_ampl=xtalk_ampl,
        decay_factor=decay_factor,
        static_phases_ampl=2 * torch.pi,
        noise=noise,
    )
    cal_path = cal_dir / "calibration.pkl"
    gt_processor.export_calibration(
        cal_path,
        state_dict={
            "static_phases": sp,
            "xtalk": xt,
            "nl_factor": nl,
            "sigma": sigma,
        },
    )
    gt_processor.load_calibration(cal_path)

    # 3. Generate random currents and simulate ideal vs. experimental responses
    Log.info(f"Synthetic Dataset Generation for N={n_modes}")
    start_t = time.perf_counter()

    currents = generate_random_currents(gt_processor, current_ampl=current_ampl, batch_size=num_samples)

    with torch.no_grad():
        phases_ideal = ideal_processor.phases_from_currents(currents)
        u_the = ideal_processor.U_from_phases(phases_ideal)
        u_exp = gt_processor(currents) ** 2  # optical power matrices |U_exp|^2

    baseline_fid = amplitude_fidelity(u_the.abs(), torch.sqrt(u_exp)).mean().item()
    Log.info(f"Samples generated : {num_samples}")
    Log.info(f"Elapsed time      : {time.perf_counter() - start_t:.3f} s")
    Log.info(f"Baseline fidelity : {baseline_fid:.4f}")

    # 4. Save dataset in the format expected by calibration.load_data()
    dataset = {
        "u_the": u_the.cpu(),
        "u_exp": u_exp.cpu(),
        "currents": currents.cpu(),
    }
    dataset_path = data_dir / "dataset.pkl"
    with open(dataset_path, "wb") as f:
        pickle.dump(dataset, f, protocol=pickle.HIGHEST_PROTOCOL)

    Log.info(f"Dataset saved to  : {dataset_path}")
    Log.info(f"Calibration saved to: {cal_path}")

    return cal_path, dataset_path


def generate_all_synthetic_datasets(
    mode_list: list[int] = [20, 24, 32],
    num_samples: int | None = None,
    samples_per_param: float = 1.25,
    xtalk_ampl: float = 0.06,
    decay_factor: float = 0.2,
    noise: float = 0.05,
    dtype: torch.dtype = torch.float32,
    arch: str = "bell",
    seed: int | None = 42,
) -> dict[int, tuple[pathlib.Path, pathlib.Path]]:
    """Generate synthetic calibration and datasets for multiple mode counts.

    Parameters
    ----------
    mode_list : list[int], optional
        List of mode counts to generate datasets for. Default is [20, 24, 32].
    num_samples : int, optional
        Number of samples to generate per mode count. If None, auto-scaled.
    samples_per_param : float, optional
        Multiplier for number of free parameters. Default is 1.25.
    xtalk_ampl : float, optional
        Cross-talk amplitude. Default is 0.06.
    decay_factor : float, optional
        Thermal decay factor. Default is 0.2.
    noise : float, optional
        Noise fraction. Default is 0.05.
    dtype : torch.dtype, optional
        Data type. Default is torch.float32.
    arch : str, optional
        Architecture type. Default is "bell".
    seed : int, optional
        Base random seed. Default is 42.

    Returns
    -------
    dict[int, tuple[pathlib.Path, pathlib.Path]]
        Mapping from n_modes to (calibration_path, dataset_path).
    """
    results = {}
    for n_modes in mode_list:
        Log.info(f"{'='*60}")
        Log.info(f"Generating synthetic data for N={n_modes} modes")
        Log.info(f"{'='*60}")
        cal_path, data_path = generate_synthetic_dataset(
            n_modes=n_modes,
            num_samples=num_samples,
            samples_per_param=samples_per_param,
            xtalk_ampl=xtalk_ampl,
            decay_factor=decay_factor,
            noise=noise,
            dtype=dtype,
            arch=arch,
            seed=seed + n_modes if seed is not None else None,
        )
        results[n_modes] = (cal_path, data_path)
    return results


if __name__ == "__main__":
    # Generate for N=20, 24, 32 modes
    mode_list = [20, 24, 32]
    # num_samples = None means auto-scale: samples_per_param * n_phases
    num_samples = None
    samples_per_param = 1.25
    xtalk_ampl = 0.06
    decay_factor = 0.2
    noise = 0.05
    dtype = torch.float32
    arch = "bell"
    seed = 42

    results = generate_all_synthetic_datasets(
        mode_list=mode_list,
        num_samples=num_samples,
        samples_per_param=samples_per_param,
        xtalk_ampl=xtalk_ampl,
        decay_factor=decay_factor,
        noise=noise,
        dtype=dtype,
        arch=arch,
        seed=seed,
    )

    Log.info(f"{'='*60}")
    Log.info("Summary of generated datasets:")
    for n_modes, (cal_path, data_path) in results.items():
        Log.info(f"  N={n_modes}: calibration={cal_path.name}, dataset={data_path.name}")

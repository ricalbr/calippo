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

import math
import pathlib
import pickle
import time
from typing import Any

import torch

from calippo.models import Bell, Clements
from calippo.models.base import Mesh
from calippo.tools import amplitude_fidelity
from calippo.train_logger import Log

DATA_DIR = pathlib.Path(__file__).resolve().parents[2] / "data"  # where the datasets and their calibrations are written


def generate_random_calibration(
    model: Mesh,
    xtalk_ampl: float = 0.093,
    decay_factor: float = 0.22,
    falloff: float = 1.0,
    static_phases_std: float = torch.pi / 4,
    noise: float = 0.05,
    nl_ampl: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random calibration of a plausible chip: every parameter comes from what causes it in the fabrication.

    The amplitudes are those measured on four real chips.

    - **Static phases**: each waveguide has a random phase error in each layer. A phase of the mesh is the difference
      between two arms, summed over the layers where its light travels (``Mesh.light_paths``). So the phases that depend
      on one layer are concentrated around 0, and the external ones of Clements, which add up many, are almost uniform.
    - **Cross-talk**: the heat of each phase shifter changes with its resistance, equal for all the waveguides, and with
      the position of each waveguide. The errors are on the heat, not on the coefficients, so the small coefficients
      between distant waveguides have a larger relative error.
    - **Non-linear factors**: the resistance grows with the temperature. This depends on the metal: positive, and almost
      equal for all the phase shifters of a chip.
    - **Splitting angles**: between 45:55 and 55:45, similar in nearby beam splitters, because the writing conditions
      drift slowly across the chip.

    Parameters
    ----------
    model : Mesh
        Photonic processor mesh instance defining geometry, device, and dtype.
    xtalk_ampl : float, optional
        Phase per squared current on the heated waveguide in rad/mA2. Default is 0.093.
    decay_factor : float, optional
        Fraction of that heat on the nearest waveguides, in ``(0, 1)``. Default is 0.22.
    falloff : float, optional
        Exponent of the decrease of the heat with the distance. Default is 1.
    static_phases_std : float, optional
        Standard deviation in rad of the static phase between two waveguides, in one layer. Default is ``pi / 4``.
    noise : float, optional
        Largest relative error of the resistance of each phase shifter, of its heat on each waveguide, and of its
        non-linear factor (uniform in ``[-noise, +noise]``). Default is 0.05.
    nl_ampl : float, optional
        Relative increase of the resistance at the current that shifts the heated waveguide by 2pi. About 0 for chromium
        and 0.5 for gold. Default is 0.05.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        - static_phases (rad)
        - xtalk matrix (rad/mA2)
        - non_linear factor (1/mA2)
        - MZI splitting ratio angle (rad)
    """
    N, P = model.n_modes, model.n_phases
    like: dict[str, Any] = {"device": model.device, "dtype": model.dtype}

    def spread(*shape: int) -> torch.Tensor:
        return 1 + noise * (2 * torch.rand(*shape, **like) - 1)

    upper, lower = model.light_paths(N)[2].to(model.device)
    layers = torch.arange(upper.shape[1], device=model.device)
    errors = static_phases_std / math.sqrt(2) * torch.randn(len(layers), N, **like)
    static_phases = torch.remainder((errors[layers, upper] - errors[layers, lower]).sum(1), 2 * torch.pi)

    scatter = spread(P, 1) * spread(P, N)
    xtalk = model.compute_crosstalk_matrix(N, xtalk_ampl, decay_factor, falloff, scatter, **like)
    # The model fixes the signs. Where the heat on the two arms is almost the same, the errors could change them
    xtalk = (xtalk * model.xtalk_sign).clamp_(min=0) * model.xtalk_sign

    nl_factor = torch.zeros(P, **like)
    if model.non_linear:
        nl_factor = nl_ampl * xtalk_ampl / (2 * torch.pi) * spread(P) * model.static_phases_mask

    sigma = torch.full((P // 2,), torch.pi / 4, **like)
    if model.unbalanced_beam_splitters:
        # Random numbers averaged over a quarter of the chip, then made uniform between 45:55 and 55:45
        column, mode = torch.arange(N, device=model.device).unsqueeze(1), torch.arange(N - 1, device=model.device)
        position = ((column + mode) % 2 == 0).nonzero().to(model.dtype) / N
        weights = torch.exp(-0.5 * (torch.cdist(position, position) / 0.25) ** 2)
        region = weights @ torch.randn(P // 2, **like) / weights.norm(dim=1)
        sigma += math.asin(0.1) / 2 * torch.erf(region / math.sqrt(2))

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


def generate_synthetic_dataset(
    n_modes: int,
    num_samples: int | None = None,
    samples_per_param: float = 1.25,
    xtalk_ampl: float = 0.093,
    decay_factor: float = 0.22,
    falloff: float = 1.0,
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
        Phase per squared current on the heated waveguide in rad/mA2. Default is 0.093.
    decay_factor : float, optional
        Fraction of the heat on the nearest waveguides. Default is 0.22.
    falloff : float, optional
        Exponent of the decrease of the heat with the distance. Default is 1.
    noise : float, optional
        Largest relative error of the cross-talk and non-linear factors. Default is 0.05. The static phases and the
        beam splitters are random also without it.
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

    # Instantiate ground-truth processor and ideal reference processor
    mesh = Bell if arch.lower() == "bell" else Clements
    gt_processor = mesh(
        n_modes=n_modes,
        non_linear=True,
        unbalanced_beam_splitters=True,
        dtype=dtype,
        verbose=False,
    )
    ideal_processor = mesh(
        n_modes=n_modes,
        non_linear=True,
        unbalanced_beam_splitters=True,
        dtype=dtype,
        verbose=False,
    )
    # A phase shifter heats both arms. As in the lab, the largest current gives a 2pi difference between them
    self_gain = xtalk_ampl * (1 - decay_factor)
    current_ampl = math.sqrt(2 * torch.pi / self_gain)

    # Re-initialize ideal processor with simple diagonal cross-talk (no off-diagonal crosstalk)
    device = gt_processor.device
    with torch.no_grad():
        ideal_xtalk = torch.eye(ideal_processor.n_phases, dtype=dtype, device=device) * self_gain
        ideal_xtalk = ideal_xtalk * ideal_processor.xtalk_mask.to(dtype)
        ideal_processor.xtalk.copy_(ideal_xtalk)

    # Dataset size
    total_params = gt_processor.training_parameters
    if num_samples is None:
        num_samples = int(total_params * samples_per_param)
        # Round up to nearest 1000
        num_samples = ((num_samples + 999) // 1000) * 1000
    Log.info(
        f"N={n_modes}: total trainable params = {total_params}, samples = {num_samples} ({samples_per_param}x rounded up to 1k)"
    )

    cal_dir = DATA_DIR / "synthetic_calibrations" / f"{arch.upper()}{n_modes}"
    data_dir = DATA_DIR / "synthetic_datasets" / f"{arch.upper()}{n_modes}"
    cal_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Generate, export, and load random ground-truth calibration
    sp, xt, nl, sigma = generate_random_calibration(
        gt_processor,
        xtalk_ampl=xtalk_ampl,
        decay_factor=decay_factor,
        falloff=falloff,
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

    # Generate random currents and simulate ideal vs. experimental responses
    Log.info(f"Synthetic Dataset Generation for N={n_modes}")
    start_t = time.perf_counter()

    currents = generate_random_currents(gt_processor, current_ampl=current_ampl, batch_size=num_samples)

    with torch.no_grad():
        phases_ideal = ideal_processor.phases_from_currents(currents)
        u_the = ideal_processor.U_from_phases(phases_ideal)
        u_exp = gt_processor(currents) ** 2  # optical power matrices |U_exp|^2

    baseline_fid = amplitude_fidelity(u_the.abs(), torch.sqrt(u_exp)).mean().item()
    Log.data(f"Samples generated : {num_samples}")
    Log.data(f"Elapsed time      : {time.perf_counter() - start_t:.3f} s")
    Log.data(f"Baseline fidelity : {baseline_fid:.4f}")

    # Save dataset in the format expected by calibration.load_data()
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


if __name__ == "__main__":
    mode_list = [6, 8, 12, 16, 20, 24, 32]
    mode_list = [6, 8, 12, 16]
    num_samples = None
    samples_per_param = 1.5
    xtalk_ampl = 0.07
    decay_factor = 0.2
    noise = 0.05
    dtype = torch.float32
    arch = "bell"
    seed = 1312

    results = {}
    for n_modes in mode_list:
        Log.info(f"Generating synthetic data for N={n_modes} modes".upper())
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
        print()

    Log.info("\n\nSummary of generated datasets:")
    for n_modes, (cal_path, data_path) in results.items():
        Log.info(f"  N={n_modes}: calibration={cal_path.name}, dataset={data_path.name}")

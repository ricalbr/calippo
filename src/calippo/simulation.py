# TODO:
#  - Add simulation for Clements. We need to implement the full remapping.
#  - Is everything ok for CUDA? e.g. float32/64, etc.
#  - Compare random calibration to experimental ones to verify the physics. 

"""
@author: Andrea Crespi, Francesco Ceccarelli, Riccardo Albiero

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
"""

from __future__ import annotations

import math
import pathlib
import pickle
import time

import torch

from calippo.models.base import Mesh


def generate_random_calibration(
    model: Mesh,
    xtalk_ampl: float,
    decay_factor: float = 0.5,
    static_phases_ampl: float = 2 * torch.pi,
    noise: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generate a physical random calibration for simulation purposes.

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

    # Generate static phases
    static_phases = (torch.rand(P, device=device, dtype=dtype) * static_phases_ampl) % (2 * torch.pi)

    # 1. Per-column thermal decay across all N waveguides (rows) for each heater (cols)
    wg = torch.arange(N, device=device, dtype=dtype)
    heaters = torch.arange(N - 1, device=device, dtype=dtype)
    dist = (wg[:, None] - heaters[None, :]).abs()  # (N, N - 1)
    col_response = (xtalk_ampl * (decay_factor**dist)).unsqueeze(0).expand(N, N, N - 1).clone()

    # 2. Subtract the bottom reference waveguide (row N - 1) from every column
    net_col = col_response[:, :-1, :] - col_response[:, -1:, :]  # (N, N - 1, N - 1)

    # 3. Differential MZI contributions on first column (pairs (2k, 2k+1)) and last column (pairs (2k+1, 2k+2))
    net_col[0, :-1:2, :] -= net_col[0, 1::2, :]
    net_col[0, 1::2, :] = 0.0
    net_col[0, :, 1::2] = 0.0

    net_col[-1, 1::2, :] -= net_col[-1, 2::2, :]
    net_col[-1, ::2, :] = 0.0
    net_col[-1, :, ::2] = 0.0

    xtalk = torch.block_diag(*net_col.unbind(0))  # (P, P)

    # 4. Add relative noise up to `noise` fraction of each element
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
        sigma += 0.0125 * torch.pi * (torch.rand(P // 2, device=device, dtype=dtype) - 0.5)  # BS as unbalanced as 45/55

    return static_phases, xtalk, nl_factor, sigma


def generate_random_currents(model: Mesh, current_ampl: float, batch_size: int | None = None) -> torch.Tensor:
    """
    Generate random currents in mA. Supports single vectors or batches.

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


if __name__ == "__main__":
    from calippo.models import Bell, Clements
    from calippo.tools import amplitude_fidelity

    n_modes = 12
    num_samples = 4000
    xtalk_ampl = 0.06
    decay_factor = 0.2
    noise = 0.05
    current_ampl = math.sqrt(2 * torch.pi / xtalk_ampl)
    dtype = torch.float32

    root_dir = pathlib.Path(__file__).resolve().parents[2]
    cal_dir = root_dir / "data" / "synthetic_calibrations"
    data_dir = root_dir / "data" / "synthetic_datasets"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Instantiate ground-truth Bell processor and ideal reference processor
    gt_processor = Bell(
        n_modes=n_modes,
        non_linear=True,
        unbalanced_beam_splitters=True,
        dtype=dtype,
    )
    ideal_processor = Bell(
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
    cal_path = cal_dir / f"bell_{n_modes}modes_random_cal.pkl"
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
    print(" Synthetic Dataset Generation ".center(55, "-"))
    start_t = time.perf_counter()

    currents = generate_random_currents(gt_processor, current_ampl=current_ampl, batch_size=num_samples)

    with torch.no_grad():
        phases_ideal = ideal_processor.phases_from_currents(currents)
        u_the = ideal_processor.U_from_phases(phases_ideal)
        u_exp = gt_processor(currents) ** 2  # optical power matrices |U_exp|^2

    baseline_fid = amplitude_fidelity(u_the.abs(), torch.sqrt(u_exp)).mean().item()
    print(f"  Samples generated : {num_samples}")
    print(f"  Elapsed time      : {time.perf_counter() - start_t:.3f} s")
    print(f"  Baseline fidelity : {baseline_fid:.4f}")

    # 4. Save dataset in the format expected by calibration.load_data()
    dataset = {
        "u_the": u_the.cpu(),
        "u_exp": u_exp.cpu(),
        "currents": currents.cpu(),
    }
    dataset_path = data_dir / f"bell_{n_modes}modes_random_data.pkl"
    with open(dataset_path, "wb") as f:
        pickle.dump(dataset, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"  Dataset saved to  : {dataset_path}")
    print("-" * 55 + "\n")

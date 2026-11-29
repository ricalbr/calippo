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
    Generate random current vectors or batches masked to the active shifters
    of a mesh architecture.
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
    static_phases_ampl: float,
    noise: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generate a random calibration (static phases and cross-talk) for
    simulation purposes.

    Parameters
    ----------
    model : Mesh
        Photonic processor mesh instance defining topology, masks, device, and dtype.
    xtalk_ampl : float
        Average current-squared to phase gain (diagonal of the matrix) in rad/mA2.
    static_phases_ampl : float
        Amplitude for initial random static phase distribution in rad.
    noise : float, optional
        Noise amount on both diagonal and cross-talks. If None, defaults to xtalk_ampl/10.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        - static_phases (rad)
        - xtalk matrix (rad/mA2)
        - non_linear factor (rad/mA4)
        - MZI splitting ratio angle (rad)
    """

    # Set noise level
    if noise is None:
        noise = xtalk_ampl / 10.0

    device = model.device
    dtype = model.dtype

    # Retrieve architectural mask and cross-talk sign matrix
    sp_mask = model.static_phases_mask.to(device=device, dtype=dtype)
    xt_sign = model.xtalk_sign.to(device=device, dtype=dtype)

    # Generate static phases
    static_phases = (torch.rand(model.n_phases, device=device, dtype=dtype) * static_phases_ampl) % (2 * torch.pi)
    static_phases = static_phases * sp_mask

    # Generate cross-talk matrix enforcing both sparsity mask and physical signs
    xtalk = torch.eye(model.n_phases, device=device, dtype=dtype) * xtalk_ampl
    xtalk += (torch.rand(model.n_phases, model.n_phases, device=device, dtype=dtype) - 0.5) * noise
    xtalk = xtalk.abs() * xt_sign

    # Generate non-linear factor
    if model.non_linear:
        nl_factor = torch.full((model.n_phases,), noise / (2 * torch.pi), dtype=dtype, device=device)
        nl_factor = nl_factor * sp_mask
    else:
        nl_factor = torch.zeros(model.n_phases, dtype=dtype, device=device)

    # Generate MZI splitting ratio angle
    sigma = torch.pi / 4 * torch.ones(model.n_phases // 2, dtype=dtype, device=device)

    if model.unbalanced_beam_splitters:
        sigma += (
            0.0125 * torch.pi * (torch.rand(model.n_phases // 2, device=device, dtype=dtype) - 0.5)
        )  # BS as unbalanced as 45/55
        # sigma += 0.0250 * torch.pi * (torch.rand(model.n_phases // 2, device=device, dtype=dtype) - 0.5)  # BS as unbalanced as 40/60

    return static_phases, xtalk, nl_factor, sigma

def generate_random_currents(model: Mesh, current_ampl: float, batch_size: int | None = None) -> torch.Tensor:
    """
    Generate random currents in mA. Supports single vectors or batches.

    Parameters
    ----------
    model : Mesh
        Photonic processor mesh instance defining phase count, mask, and device.
    current_ampl : float
        Maximum current amplitude in mA.
    batch_size : int, optional
        If provided, generates a batch of shape (batch_size, n_phases).

    Returns
    -------
    torch.Tensor
        Tensor of randomized currents in mA.
    """
    # Check dimension in order to provide always squeezed shape
    if batch_size is None:
        I = torch.sqrt(torch.rand(model.n_phases, device=model.device)) * current_ampl
    else:
        I = torch.sqrt(torch.rand(batch_size, model.n_phases, device=model.device)) * current_ampl

    # Return only useful currents
    return I.mul_(model.static_phases_mask.to(device=I.device, dtype=I.dtype))


if __name__ == "__main__":
    from calippo.models import Bell, Clements
    from calippo.tools import amplitude_fidelity

    n_modes = 6
    num_samples = 1000
    xtalk_ampl = 0.06
    current_ampl = math.sqrt(2 * torch.pi / xtalk_ampl)
    dtype = torch.float64

    root_dir = pathlib.Path(__file__).resolve().parents[2]
    cal_dir = root_dir / "data" / "synthetic_calibrations"
    data_dir = root_dir / "data" / "synthetic_datasets"
    data_dir.mkdir(parents=True, exist_ok=True)

    for name, mesh_cls in (("clements", Clements), ("bell", Bell)):
        # 1. Instantiate ground-truth processor and ideal reference processor
        gt_processor = mesh_cls(
            n_modes=n_modes,
            non_linear=True,
            unbalanced_beam_splitters=True,
            dtype=dtype,
        )
        ideal_processor = mesh_cls(
            n_modes=n_modes,
            non_linear=True,
            unbalanced_beam_splitters=True,
            dtype=dtype,
        )

        # 2. Generate, export, and load random ground-truth calibration
        sp, xt, nl, sigma = generate_random_calibration(
            gt_processor,
            xtalk_ampl=xtalk_ampl,
            static_phases_ampl=2 * torch.pi,
        )
        cal_path = cal_dir / f"{name}_{n_modes}modes_random_cal.pkl"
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
        print(f" {name.upper()} Synthetic Dataset Generation ".center(55, "-"))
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
        dataset_path = data_dir / f"{name}_{n_modes}modes_random_data.pkl"
        with open(dataset_path, "wb") as f:
            pickle.dump(dataset, f, protocol=pickle.HIGHEST_PROTOCOL)

        print(f"  Dataset saved to  : {dataset_path}")
        print("-" * 55 + "\n")
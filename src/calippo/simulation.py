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
"""

from __future__ import annotations

import math
import pathlib
import time
from typing import Any

import torch

from calippo.models import Bell, Clements
from calippo.models.base import Mesh
from calippo.tools import amplitude_fidelity, save_pickle
from calippo.train_logger import Log

DATA_DIR = pathlib.Path(__file__).resolve().parents[2] / "data"  # default folder of the datasets and their calibrations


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

    upper, lower = model.light_paths(N, model.redundant)[2].to(model.device)
    layers = torch.arange(upper.shape[1], device=model.device)
    errors = static_phases_std / math.sqrt(2) * torch.randn(len(layers), N, **like)
    static_phases = torch.remainder((errors[layers, upper] - errors[layers, lower]).sum(1), 2 * torch.pi)

    scatter = spread(P, 1) * spread(P, N)
    xtalk = model.compute_crosstalk_matrix(N, xtalk_ampl, decay_factor, falloff, scatter, **like, redundant=model.redundant)
    # The model fixes these signs. Where the heat on the two arms is almost the same, the errors could change them
    kept = xtalk.view(-1)[model.xtalk_sign_free]
    xtalk = (xtalk * model.xtalk_sign).clamp_(min=0) * model.xtalk_sign
    xtalk.view(-1)[model.xtalk_sign_free] = kept

    nl_factor = torch.zeros(P, **like)
    if model.non_linear:
        nl_factor = nl_ampl * xtalk_ampl / (2 * torch.pi) * spread(P) * model.heater_mask

    sigma = torch.full((model.n_mzis,), torch.pi / 4, **like)
    if model.unbalanced_beam_splitters:
        # Random numbers averaged over a quarter of the chip, then made uniform between 45:55 and 55:45
        column, mode = torch.arange(N, device=model.device).unsqueeze(1), torch.arange(N - 1, device=model.device)
        position = ((column + mode) % 2 == 0).nonzero().to(model.dtype) / N
        weights = torch.exp(-0.5 * (torch.cdist(position, position) / 0.25) ** 2)
        region = weights @ torch.randn(model.n_mzis, **like) / weights.norm(dim=1)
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
    shape = (model.n_phases,) if batch_size is None else (batch_size, model.n_phases)
    return torch.rand(shape, device=model.device, dtype=model.dtype).sqrt() * current_ampl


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
    folder: str | pathlib.Path | None = None,
    redundant: bool = False,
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
    folder : str or pathlib.Path, optional
        Where to write ``synthetic_calibrations/`` and ``synthetic_datasets/``, replacing the files of the same mesh.
        Default is ``data/`` in the repository.
    redundant : bool, optional
        Bell chip with a heater on every waveguide, all with a current (see ``Mesh``). Default is False.

    Returns
    -------
    tuple[pathlib.Path, pathlib.Path]
        Paths to the calibration file and dataset file.
    """
    if seed is not None:
        torch.manual_seed(seed)
    start = time.perf_counter()

    mesh = Bell if arch.lower() == "bell" else Clements
    processor = mesh(
        n_modes, non_linear=True, unbalanced_beam_splitters=True, dtype=dtype, verbose=False, redundant=redundant
    )
    if num_samples is None:  # rounded up to a multiple of 1000
        num_samples = math.ceil(int(samples_per_param * processor.training_parameters) / 1000) * 1000
    Log.info(f"N={n_modes}: {processor.training_parameters} trainable parameters, {num_samples} samples")

    values = generate_random_calibration(processor, xtalk_ampl, decay_factor, falloff, noise=noise)
    # A phase shifter heats both arms. As in the lab, the largest current gives a 2pi difference between them
    self_gain = xtalk_ampl * (1 - decay_factor)
    currents = generate_random_currents(processor, math.sqrt(2 * torch.pi / self_gain), num_samples)

    folder, name = pathlib.Path(folder or DATA_DIR), f"{arch.upper()}{n_modes}{'_REDUNDANT' if redundant else ''}"
    cal_path = folder / "synthetic_calibrations" / name / "calibration.pkl"
    data_path = folder / "synthetic_datasets" / name / "dataset.pkl"
    with torch.no_grad():
        # Target: the new mesh is still ideal, without its cross-talk every phase depends on one current
        processor.xtalk.zero_().fill_diagonal_(self_gain).mul_(processor.xtalk_mask)
        u_the = processor.U_from_phases(processor.phases_from_currents(currents))
        # Measurement: the same mesh with the random calibration
        processor.export_calibration(cal_path, dict(zip(("static_phases", "xtalk", "nl_factor", "sigma"), values)))
        processor.load_calibration(cal_path)
        u_exp = processor(currents) ** 2  # power

    save_pickle(data_path, {"u_the": u_the.cpu(), "u_exp": u_exp.cpu(), "currents": currents.cpu()})
    Log.data(f"Baseline fidelity : {amplitude_fidelity(u_the, u_exp.sqrt()).mean().item():.4f}")
    Log.info(f"Dataset saved to {data_path} ({time.perf_counter() - start:.1f} s)")
    return cal_path, data_path


if __name__ == "__main__":
    for n_modes in (6, 8, 12, 16):
        generate_synthetic_dataset(
            n_modes, samples_per_param=1.5, xtalk_ampl=0.07, decay_factor=0.2, arch="bell", seed=1312 + n_modes
        )

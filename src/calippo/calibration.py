# PROJECT: Training Pipeline

# TODO:
# - Make trainer and pipeline modular
#     - Current configuration is standard
#     - Modular Pipeline means design custom pipelines and checks/callbacks to manage and stop epochs as well as
#     optimizers and schedulers
#     - Modular Trainer means change it's component. It can be set up with custom loss function, custom optimizer, custom
#     scheduler

# DONE:
# - Move to CUDA-compatible code
#     - get_device() checks wheter CUDA is available and use it in every tensor in the model (see tools.py)
# - Optimize code speed (in-place operations wherever possible, all CUDA-compatible)
# - Move from an absolute min_loss_delta to a relative one
#     - A low absolute delta is ineffective early in training, when loss is high and the model is exploring the solution space
#     - A low delta is needed near the end of training, when loss is low, so the relative threshold scales with the loss
# - Compute the sign cross-talk matrix computationally
#     - cross-talk matrix valid for any N-mode photonic chips with Clements or Bell layout.
# - Check if model is properly reset after each restart
# - Study cross-talk checking and fixing frequency
#     - Observed large jumps in loss evolution when the cross-talk matrix is checked and fixed
#     - Investigate whether checking and fixing it more often improves convergence

"""
Calibration and training pipeline for Universal Photonic Processors (UPP).

This module provides a complete training pipeline for calibrating digital twin
models against experimental data, including physics-informed initialization,
learning rate finding, curriculum learning, crosstalk anomaly detection,
and checkpointing.

Classes
-------
TrainingConfig
    Dataclass containing all training hyperparameters.
CrosstalkManager
    Mesh-aware crosstalk anomaly detection and correction.
Trainer
    Single-epoch training loop with optimizer and scheduler management.
TrainingPipeline
    Full training orchestration with initialization, curriculum, and escape logic.

Functions
---------
linear_init_parameters
    Physics-informed L-BFGS pre-conditioning of static phases and crosstalk.
apply_constraints
    Enforce physical parameter constraints (positivity, sign consistency).
state_dict_to_cpu
    Create detached CPU copy of model state dict for checkpointing.
lr_finder
    Learning rate range test for optimal learning rate selection.
reinitialize_model_parameters
    Random reinitialization of model parameters.
load_data
    Load and preprocess experimental calibration data from disk.
"""

from __future__ import annotations

import copy
import math
import pathlib
import pickle
import time
from dataclasses import dataclass
from typing import Callable, Literal
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch

from calippo.tools import (
    amplitude_fidelity,
    make_real_border,
    sinkhorn,
)


@dataclass
class TrainingConfig:
    """Configuration dataclass for the calibration training pipeline.

    Attributes
    ----------
    seed : int
        Random seed for reproducibility (torch, numpy, CUDA). Default is 42.
    train_ratio : float
        Fraction of data used for training (rest for testing). Default is 0.8.
    current_2pi : float
        Current in mA that produces a 2π phase shift, used for initialization
        scaling. Default is 10.0.
    target_fidelity : float
        Target test fidelity for early stopping. Default is 0.9999.
    max_epochs : int
        Maximum number of training epochs. Default is 50000.
    check_interval : int
        Evaluation frequency in epochs. Default is 250.
    escape_patience : int
        Epochs without improvement before triggering escape logic. Default is 500.
    max_escape_attempts : int
        Maximum number of escape restarts. Default is 10.
    min_loss_rel_delta : float
        Relative loss improvement threshold for stagnation detection. Default is 0.01.
    xt_check_interval : int
        Crosstalk anomaly check frequency in epochs (0 to disable). Default is 1000.
    initial_lr : float
        Initial learning rate (overridden by LR finder). Default is 1e-3.
    lr_scheduler_patience : int
        ReduceLROnPlateau scheduler patience. Default is 200.
    lr_scheduler_factor : float
        LR reduction factor for ReduceLROnPlateau. Default is 0.5.
    optimizer : str
        Optimizer type: 'adam', 'adam+lbgs', 'cosine', 'onecycle'. Default is 'adam'.
    max_lr : float
        Upper bound for LR finder search. Default is 1.0.
    loss : str
        Loss function type: 'mse', 'fidelity', 'hybrid'. Default is 'hybrid'.
    fidelity_weight : float
        Weight for fidelity term in hybrid loss. Default is 0.5.
    nl_unfreeze_fid : float
        Fidelity threshold to unfreeze non-linear factors. Default is 0.99.
    sigma_unfreeze_fid : float
        Fidelity threshold to unfreeze beam splitter angles. Default is 0.98.
    checkpoint_interval : int
        Checkpoint save frequency in epochs. Default is 1000.
    checkpoint_dir : str
        Directory for checkpoint files. Default is 'checkpoints/'.
    grad_clip_norm : float
        Maximum gradient norm for clipping. Default is 1.0.
    use_amp : bool
        Enable automatic mixed precision (float32 forward). Default is False.
    """

    # Reproducibility
    seed: int = 42

    # Single-Run Params (replaces multi-start)
    train_ratio: float = 0.8
    current_2pi: float = 10.0
    target_fidelity: float = 0.9999
    max_epochs: int = 50000
    check_interval: int = 250

    # Stagnation & Escape Params
    escape_patience: int = 500
    max_escape_attempts: int = 10
    min_loss_rel_delta: float = 0.01
    xt_check_interval: int = 2000  # epochs; 0 = off

    # Optimization
    initial_lr: float = 1e-3  # will be overridden by lr_finder
    lr_scheduler_patience: int = 200
    lr_scheduler_factor: float = 0.5
    optimizer: Literal["adam", "adam+lbgs", "cosine", "onecycle"] = "adam"
    max_lr: float = 1.0  # for lr_finder

    # Loss
    loss: Literal["mse", "fidelity", "hybrid"] = "hybrid"
    fidelity_weight: float = 0.5

    # Curriculum
    nl_unfreeze_fid: float = 0.95
    sigma_unfreeze_fid: float = 0.90

    # Checkpointing
    checkpoint_interval: int = 1000
    checkpoint_dir: str = "checkpoints/"

    # Gradient clipping
    grad_clip_norm: float = 1.0

    # AMP (float32 forward, float64 accumulation)
    use_amp: bool = False


def linear_init_parameters(
    model,
    I_train,
    U_mag_train,
    current_2pi: float = 10.0,
    max_iter: int = 60,
    xt_reg: float = 1e-4,
    fid_weight: float = 0.5,
):
    """Precondition `static_phases` and `xtalk` on (I_train -> U_mag_train) with L-BFGS.

    Performs a limited-memory BFGS optimization to find initial values for
    static phases and crosstalk matrix that minimize the MSE + fidelity loss
    on the training data. Keeps the current parameters if fidelity does not improve.

    Parameters
    ----------
    model : Mesh
        Photonic processor model instance.
    I_train : torch.Tensor
        Training currents of shape (B, P) in mA.
    U_mag_train : torch.Tensor
        Target amplitude matrices of shape (B, N, N).
    current_2pi : float, optional
        Current for 2π phase shift, used for crosstalk initialization. Default is 10.0.
    max_iter : int, optional
        Maximum L-BFGS iterations. Default is 60.
    xt_reg : float, optional
        L2 regularization weight for crosstalk matrix. Default is 1e-4.
    fid_weight : float, optional
        Weight for fidelity term in loss. Default is 0.5.

    Returns
    -------
    None
        Updates model parameters in-place if fidelity improves.
    """
    dtype, device = model.dtype, model.device

    # Constant masks and inputs
    sp_mask = (model.static_phases_mask > 0).to(dtype)
    xt_sign = (model.xtalk_mask > 0).to(dtype) * model.xtalk_sign
    I2 = (I_train**2).to(dtype)
    U_target = U_mag_train.to(dtype)

    # Nominal crosstalk, stored as the inverse softplus so the optimizer works unconstrained
    nominal_xt = max(2 * math.pi / max(current_2pi**2, 1e-6), 1e-4)
    xt_raw_init = math.log(math.expm1(min(nominal_xt, 20.0)))

    with torch.no_grad():
        model.M = model._compute_mixing_layer()
        if model.non_linear:
            model.nl_factor.zero_()
            model.nl_factor.requires_grad_(False)

        sp = torch.nn.Parameter(model.static_phases.detach() * sp_mask)
        xt = torch.nn.Parameter(torch.full_like(model.xtalk, xt_raw_init))

    def fit_terms():
        sp_eff = sp * sp_mask
        xt_eff = torch.nn.functional.softplus(xt) * xt_sign
        phases = sp_eff + I2 @ xt_eff.T
        u_mag = torch.abs(model.U_from_phases(phases))
        fid = amplitude_fidelity(U_target, u_mag).mean()
        loss = torch.nn.functional.mse_loss(u_mag, U_target) + fid_weight * (1.0 - fid) + xt_reg * xt_eff.pow(2).mean()
        return loss, fid, sp_eff, xt_eff

    with torch.no_grad():
        fid_start = fit_terms()[1].item()

    optimizer = torch.optim.LBFGS(
        [sp, xt],
        lr=1.0,
        max_iter=max_iter,
        max_eval=int(1.5 * max_iter),
        history_size=20,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
    )

    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss, _, _, _ = fit_terms()
        loss.backward()
        return loss

    try:
        optimizer.step(closure)
    except RuntimeError as e:
        warnings.warn(f"L-BFGS stopped early: {e}")

    with torch.no_grad():
        _, fid_end, sp_eff, xt_eff = fit_terms()
        if fid_end.item() > fid_start:
            model.static_phases.copy_(sp_eff)
            model.xtalk.copy_(xt_eff)

    apply_constraints(model)


def apply_constraints(model):
    """Enforce physical parameter constraints in-place.

    Applies the following constraints to maintain physical validity:
    - Crosstalk matrix: absolute values with correct sign structure
    - Non-linear factor: absolute values (for non-linear models)

    Parameters
    ----------
    model : Mesh
        Photonic processor model instance.

    Returns
    -------
    None
        Modifies model parameters in-place.
    """
    # in-line updates
    with torch.no_grad():
        model.xtalk.abs_().mul_(model.xtalk_sign)
        if model.non_linear:  # for a linear model nl_factor is identically zero
            model.nl_factor.abs_()


def state_dict_to_cpu(model):
    """Create detached CPU copy of model state dict for checkpointing.

    Keeping checkpoints on the CPU makes the saved pickle loadable on machines
    without CUDA, and does not hold GPU memory. `load_state_dict` copies the
    tensors back onto whatever device the model lives on.

    Parameters
    ----------
    model : torch.nn.Module
        Model instance.

    Returns
    -------
    OrderedDict
        CPU tensors detached from computation graph.
    """
    sd = model.state_dict()
    return type(sd)((k, v.detach().cpu().clone()) for k, v in sd.items())


def _plot_lr_finder(lrs, losses, optimal_lr, optimal_loss, noise_idx):
    """Plot the LR range test curve with the optimal and noise-onset points marked.

    Parameters
    ----------
    lrs : list of float
        Learning rates at each step.
    losses : list of float
        Loss values at each step.
    optimal_lr : float
        Learning rate at steepest descent point.
    optimal_loss : float
        Loss value at optimal LR.
    noise_idx : int
        Index where loss gradient turns positive (noise onset).

    Returns
    -------
    None
        Displays matplotlib figure.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(lrs, losses, label='Raw Loss', color='blue')
    plt.scatter(
        optimal_lr,
        optimal_loss,
        color='red',
        s=50,
        zorder=5,
        label=f'Optimal LR: {optimal_lr:.2e}',
    )
    plt.scatter(
        lrs[noise_idx],
        losses[noise_idx],
        color='orange',
        s=50,
        zorder=4,
        label='First Minimum (Noise Start)',
        marker='X',
    )
    plt.xscale('log')
    plt.xlabel('Learning Rate')
    plt.ylabel('Loss (MSE)')
    plt.title('Learning Rate Finder (Pre-Noise Steepest Descent)')
    plt.grid(True, which='both', ls='--', alpha=0.5)
    plt.legend()
    plt.show()


def lr_finder(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    i_train: torch.Tensor,
    u_target_train: torch.Tensor,
    init_lr: float = 1e-7,
    max_lr: float = 0.1,
    steps: int = 50,
    plot_result: bool = True,
) -> float:
    """Classic learning rate range test for optimal LR selection.

    Ramps the learning rate exponentially from `init_lr` to `max_lr` over
    `steps` optimizer steps, and picks the LR at the steepest point of
    descent *before* the loss starts climbing back up (which marks the
    onset of the noise-dominated regime).

    The model/optimizer state is restored to its pre-test values before
    returning, so this is a non-destructive probe.

    Parameters
    ----------
    model : torch.nn.Module
        Model to test.
    optimizer : torch.optim.Optimizer
        Optimizer instance (will be modified and restored).
    criterion : Callable
        Loss function taking (pred, target) and returning scalar loss.
    i_train : torch.Tensor
        Training input currents of shape (B, P).
    u_target_train : torch.Tensor
        Target amplitudes of shape (B, N, N).
    init_lr : float, optional
        Starting learning rate. Default is 1e-7.
    max_lr : float, optional
        Maximum learning rate. Default is 1.0.
    steps : int, optional
        Number of LR steps. Default is 100.
    plot_result : bool, optional
        Whether to display the LR finder plot. Default is True.

    Returns
    -------
    float
        Optimal learning rate (at steepest descent before noise onset).
    """
    initial_state = state_dict_to_cpu(model)
    initial_optim = copy.deepcopy(optimizer.state_dict())

    param_group = optimizer.param_groups[0]
    param_group['lr'] = init_lr
    mult = (max_lr / init_lr) ** (1 / steps)

    lrs = []
    losses = []
    best_loss = math.inf

    model.train()
    for _ in range(steps):
        optimizer.zero_grad()
        loss = criterion(model(i_train), u_target_train)
        loss_val = loss.item()  # single host-device sync per step

        # Abort the sweep early if the loss has diverged.
        if loss_val > 10 * best_loss or torch.isnan(loss):
            break

        best_loss = min(best_loss, loss_val)

        loss.backward()
        optimizer.step()

        lrs.append(param_group['lr'])
        losses.append(loss_val)
        param_group['lr'] *= mult

    # Need at least 2 points for gradient
    if len(losses) < 2:
        # Fallback: use the last LR before divergence or init_lr
        optimal_lr = lrs[-1] if lrs else init_lr
        optimal_loss = losses[-1] if losses else math.inf
    else:
        loss_grads = np.gradient(losses)

        # First index (after a 5-step warm-up) where the loss gradient turns
        # positive: the loss starts climbing again and noise dominates.
        rising = np.flatnonzero(loss_grads[5:] > 0)
        noise_idx = int(rising[0]) + 5 if rising.size else len(losses) - 1

        # Steepest descent before the noise onset (signal-dominated regime).
        steepest_idx = 0 if noise_idx < 2 else int(np.argmin(loss_grads[:noise_idx]))

        optimal_lr = lrs[steepest_idx]
        optimal_loss = losses[steepest_idx]

    # Restore the model/optimizer exactly as they were before the sweep.
    model.load_state_dict(initial_state)
    model.M = model._compute_mixing_layer()
    optimizer.load_state_dict(initial_optim)

    if plot_result:
        _plot_lr_finder(lrs, losses, optimal_lr, optimal_loss, noise_idx)

    return optimal_lr


def reinitialize_model_parameters(model, current_2pi: float) -> None:
    """Reinitialize model parameters to random/ideal values.

    Resets the photonic processor to a known initial state:
    - Static phases: random uniform in [0, 2π)
    - Crosstalk matrix: ideal diagonal coupling scaled for 2π phase shift
    - Beam splitters: all set to π/4 (balanced)
    - Non-linear factor: zeroed and frozen

    Parameters
    ----------
    model : Mesh
        Photonic processor model instance.
    current_2pi : float
        Current in mA that produces a 2π phase shift, used for crosstalk scaling.

    Returns
    -------
    None
        Modifies model parameters in-place.
    """
    with torch.no_grad():
        # Random uniform phases in [0, 2π) to explore diverse basins
        random_phases = torch.rand(model.n_phases, device=model.device, dtype=model.static_phases.dtype) * 2 * torch.pi
        model.static_phases.copy_(random_phases)

        # Reset cross-talk matrix to ideal (diagonal-only) scaled to produces a 2*pi phase shift with `current_2pi`
        ideal_xtalk = torch.eye(
            model.n_phases,
            device=model.xtalk.device,
            dtype=model.xtalk.dtype,
        )
        model.xtalk.copy_(ideal_xtalk)
        model.xtalk.mul_(2 * torch.pi / (current_2pi**2))

        # Mask the output
        model.static_phases.mul_(model.static_phases_mask)
        model.xtalk.mul_(model.xtalk_mask)

        # Reset all beam splitters to π/4
        model.sigma.fill_(torch.pi / 4)
        model.M = model._compute_mixing_layer()
        if model.unbalanced_beam_splitters:
            model.sigma.requires_grad = False

        # Reset non-linear factor
        if model.non_linear:
            model.nl_factor.zero_()
            model.nl_factor.requires_grad = False


class CrosstalkManager:
    """Stable, mesh-aware crosstalk anomaly detection and correction.

    Detects and corrects anomalous crosstalk coefficients using per-column
    statistics (Bell: column-wise cross-talk) with hysteresis to prevent
    false positives from transient optimization artifacts.

    Attributes
    ----------
    DIAG_TOLERANCE : float
        Maximum deviation of a diagonal entry from the column median (200%).
    OFFDIAG_LIMIT : float
        Maximum off-diagonal entry as fraction of column median (200%).
    OFFDIAG_RESET : float
        Value to reset offending off-diagonals to (10% of median).
    MIN_VIOLATIONS : int
        Consecutive violations required before reset (hysteresis).
    ABS_DIAG_MIN : float
        Absolute minimum for diagonal entries (1e-4).
    ABS_OFFDIAG_MAX : float
        Absolute maximum for off-diagonal entries (1.0).
    violation_counts : torch.Tensor or None
        Tracks consecutive violations per matrix element.

    Methods
    -------
    analyze_anomalies
        Per-column analysis for mesh-aware thresholds.
    reset_anomalies
        Reset confirmed anomalies with hysteresis tracking.
    """

    DIAG_TOLERANCE = 2.00  # max deviation of a diagonal entry from the column median (200%)
    OFFDIAG_LIMIT = 2.00  # max off-diagonal entry, as a fraction of the column median (200%)
    OFFDIAG_RESET = 0.10  # value an offending off-diagonal is reset to (target for blending)
    MIN_VIOLATIONS = 3  # hysteresis: require N consecutive violations before reset
    ABS_DIAG_MIN = 1e-4  # absolute minimum for diagonal (avoid flagging near-zero)
    ABS_OFFDIAG_MAX = 1.0  # absolute maximum for off-diagonal (flag only truly large)
    BLEND_FACTOR = 0.3  # soft blending factor per correction step (0.3 = 30% toward target)

    def __init__(self):
        self.violation_counts = None

    def _get_column_assignment(self, model) -> torch.Tensor:
        """
        Get column (layer) assignment for each phase shifter.
        For Bell: uses the same logic as bell_xtalk_sign to determine which
        column (0 to n_modes-1) each phase shifter belongs to.
        Returns tensor of shape (P,) with column index for each shifter.
        """
        N = model.n_modes
        P = model.n_phases
        device = model.xtalk_sign.device

        # Replicate the layer assignment from bell_xtalk_sign
        # layer = torch.arange(N).repeat_interleave(N - 1)  # shape (P,)
        layer = torch.arange(N, device=device).repeat_interleave(N - 1)
        # This gives exactly P elements, each assigned to a column 0..N-1

        # Note: edge columns (0 and N-1) have some shifters not used
        # but they still belong to those columns conceptually
        return layer

    def _compute_column_medians(self, model, diag: torch.Tensor, col_assignment: torch.Tensor) -> torch.Tensor:
        """Compute median diagonal value per column group."""
        P = model.n_phases
        n_cols = col_assignment.max().item() + 1
        col_medians = torch.full((n_cols,), 1e-8, device=diag.device, dtype=diag.dtype)

        for c in range(n_cols):
            col_mask = (col_assignment == c)
            col_diag = diag[col_mask]
            # Only consider entries where xtalk_mask is True
            used_diag = model.xtalk_mask.diagonal().bool()[col_mask]
            if used_diag.any():
                col_medians[c] = col_diag[used_diag].median().clamp_min(1e-8)
            elif col_diag.numel() > 0:
                col_medians[c] = col_diag.median().clamp_min(1e-8)

        # Map back to per-row: each row gets its column's median
        row_medians = col_medians[col_assignment]
        return row_medians, col_medians

    def analyze_anomalies(self, model):
        """Per-column analysis for mesh-aware thresholds.

        Computes per-column median of diagonal crosstalk entries and flags
        anomalies based on relative deviation from median or absolute thresholds.
        For Bell architecture, cross-talk is column-wise, so column statistics
        are more physically meaningful than row statistics.

        Parameters
        ----------
        model : Mesh
            Photonic processor model instance.

        Returns
        -------
        tuple
            (bad_diag_mask, bad_offdiag_mask, row_medians) where:
            - bad_diag_mask: Boolean mask for anomalous diagonal entries
            - bad_offdiag_mask: Boolean mask for anomalous off-diagonal entries
            - row_medians: Per-row median (mapped from column median)
        """
        with torch.no_grad():
            used = model.xtalk_mask.bool()
            P = model.n_phases

            # Per-column median of diagonal (mesh-aware)
            diag = model.xtalk.diagonal().abs()

            # Get column assignment for each phase shifter
            col_assignment = self._get_column_assignment(model)
            row_medians, col_medians = self._compute_column_medians(model, diag, col_assignment)

            # Bad diagonals: deviation from column median OR absolute threshold
            diag_used = used.diagonal()
            bad_diag_rel = (diag - row_medians).abs() > self.DIAG_TOLERANCE * row_medians
            bad_diag_abs = diag_used & (diag < self.ABS_DIAG_MIN)
            bad_diag = diag_used & (bad_diag_rel | bad_diag_abs)

            # Bad off-diagonals: compare to column median OR absolute threshold
            # Off-diagonal cross-talk only exists within same column for Bell
            offdiag_used = used & ~torch.eye(P, dtype=torch.bool, device=used.device)
            # Use column median of the victim (row) shifter
            bad_off_rel = model.xtalk.abs() > self.OFFDIAG_LIMIT * row_medians.unsqueeze(1)
            bad_off_abs = offdiag_used & (model.xtalk.abs() > self.ABS_OFFDIAG_MAX)
            bad_off = offdiag_used & (bad_off_rel | bad_off_abs)

            return bad_diag, bad_off, row_medians

    def reset_anomalies(self, model, bad_diag_mask, bad_offdiag_mask, row_medians):
        """Soft-correct confirmed anomalies with hysteresis tracking.

        Applies gradual corrections to confirmed anomalous crosstalk entries:
        - Off-diagonals: blend toward 10% of column median with correct sign
        - Diagonals: blend toward column median with correct sign
        - Corresponding static phases: re-randomized in [0, 2π) only on hard reset

        Parameters
        ----------
        model : Mesh
            Photonic processor model instance.
        bad_diag_mask : torch.Tensor
            Boolean mask for anomalous diagonal entries.
        bad_offdiag_mask : torch.Tensor
            Boolean mask for anomalous off-diagonal entries.
        row_medians : torch.Tensor
            Per-row median (mapped from column median) of diagonal crosstalk entries.

        Returns
        -------
        int
            Number of confirmed anomalous elements that were corrected.
        """
        with torch.no_grad():
            P = model.n_phases
            sign = model.xtalk_sign

            # Initialize violation counter if needed
            if self.violation_counts is None:
                self.violation_counts = torch.zeros((P, P), device=model.xtalk.device, dtype=torch.long)

            # Track violations for hysteresis
            # Convert 1D diagonal mask to 2D for proper combination with off-diagonal mask
            bad_diag_2d = torch.diag_embed(bad_diag_mask)
            total_bad = bad_diag_2d | bad_offdiag_mask
            self.violation_counts[total_bad] += 1
            self.violation_counts[~total_bad] = 0

            # Only correct where violations exceed threshold
            confirmed_bad = total_bad & (self.violation_counts >= self.MIN_VIOLATIONS)

            if confirmed_bad.any():
                confirmed_off = confirmed_bad & ~torch.eye(P, dtype=torch.bool, device=confirmed_bad.device)
                confirmed_diag = confirmed_bad.diagonal()

                # Soft blending: move toward target instead of hard reset
                beta = self.BLEND_FACTOR

                # Off-diagonals: blend toward OFFDIAG_RESET * column_median
                if confirmed_off.any():
                    off_rows, off_cols = confirmed_off.nonzero(as_tuple=True)
                    target_off = sign[confirmed_off] * self.OFFDIAG_RESET * row_medians[off_rows]
                    current_off = model.xtalk[confirmed_off]
                    model.xtalk[confirmed_off] = (1 - beta) * current_off + beta * target_off

                # Diagonals: blend toward column_median
                if confirmed_diag.any():
                    diag_indices = confirmed_diag.nonzero(as_tuple=True)[0]
                    target_diag = sign.diagonal()[confirmed_diag] * row_medians[confirmed_diag]
                    current_diag = model.xtalk.diagonal()[confirmed_diag]
                    model.xtalk.diagonal()[confirmed_diag] = (1 - beta) * current_diag + beta * target_diag

                # Static phases: only re-randomize on first confirmed violation (hard reset)
                # Check if this is the first time we're correcting these elements
                first_correction = confirmed_bad & (self.violation_counts == self.MIN_VIOLATIONS)
                if first_correction.any():
                    sp_mask = first_correction.diagonal() & model.static_phases_mask.bool()
                    n = sp_mask.sum().item()
                    if n > 0:
                        model.static_phases[sp_mask] = (
                            torch.rand(n, device=model.static_phases.device, dtype=model.static_phases.dtype) * 2 * torch.pi
                        )

                # Reset violation counts for corrected elements
                self.violation_counts[confirmed_bad] = 0

            return int(confirmed_bad.sum().item())


class Trainer:
    """Single-epoch training loop with optimizer and scheduler management.

    Handles forward/backward passes, gradient clipping, constraint enforcement,
    and learning rate scheduling for photonic processor calibration.

    Attributes
    ----------
    model : Mesh
        Photonic processor model being trained.
    config : TrainingConfig
        Training hyperparameters.
    criterion : torch.nn.Module
        Loss function (MSE by default).
    optimizer : torch.optim.Optimizer or None
        Adam optimizer (fused on CUDA).
    scheduler : torch.optim.lr_scheduler.ReduceLROnPlateau or None
        Learning rate scheduler.
    scaler : torch.cuda.amp.GradScaler or None
        AMP gradient scaler for mixed precision training.

    Methods
    -------
    init_optimizer
        Initialize or reinitialize optimizer and scheduler.
    train_one_epoch
        Execute one training epoch.
    evaluate
        Evaluate model on test data.
    """

    def __init__(self, model, config: TrainingConfig):
        self.model = model
        self.config = config
        self.criterion = torch.nn.MSELoss()
        self.optimizer = None
        self.scheduler = None
        self.scaler = torch.amp.GradScaler() if config.use_amp and model.device.type == "cuda" else None

        self.init_optimizer(lr=config.initial_lr)

    def init_optimizer(self, lr: float):
        """Initialize or reinitialize optimizer and scheduler with differential LRs.

        Parameters
        ----------
        lr : float
            Base learning rate for static_phases.

        Returns
        -------
        None
        """
        model = self.model
        # Differential learning rates per parameter group
        param_groups = [
            {"params": model.static_phases, "lr": lr, "name": "static_phases"},
            {"params": model.xtalk, "lr": lr * 0.5, "name": "xtalk"},
        ]
        if model.non_linear:
            param_groups.append({"params": model.nl_factor, "lr": lr * 0.1, "name": "nl_factor"})
        if model.unbalanced_beam_splitters:
            param_groups.append({"params": model.sigma, "lr": lr * 0.1, "name": "sigma"})

        try:
            fused = {"fused": True} if self.model.device.type == "cuda" else {}
            self.optimizer = torch.optim.Adam(param_groups, **fused)
        except (RuntimeError, ValueError):
            self.optimizer = torch.optim.Adam(param_groups)
        self.optimizer.state.clear()
        # Cosine annealing with warm restarts for better convergence
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=1000, T_mult=2, eta_min=1e-6
        )

    def train_one_epoch(self, i_train, u_train) -> float:
        """Execute one training epoch.

        Parameters
        ----------
        i_train : torch.Tensor
            Training currents of shape (B, P).
        u_train : torch.Tensor
            Target amplitudes of shape (B, N, N).

        Returns
        -------
        float
            Training loss value.

        Raises
        ------
        ValueError
            If optimizer or scheduler not initialized.
        """
        if self.optimizer is None or self.scheduler is None:
            raise ValueError(
                "Set the optimizer and scheduler before proceeding with training:\n",
                f"Optimizer = {self.optimizer}, Scheduler = {self.scheduler}",
            )

        self.model.train()
        self.optimizer.zero_grad()

        if self.scaler is not None:
            with torch.amp.autocast("cuda", dtype=torch.float32):
                pred = self.model(i_train)
                loss = self.criterion(pred, u_train)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            pred = self.model(i_train)
            loss = self.criterion(pred, u_train)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
            self.optimizer.step()

        loss_val = loss.item()
        self.scheduler.step()
        return loss_val

    def evaluate(self, i_test, u_test) -> float:
        """Evaluate model fidelity on test data.

        Parameters
        ----------
        i_test : torch.Tensor
            Test currents of shape (B, P).
        u_test : torch.Tensor
            Target amplitudes of shape (B, N, N).

        Returns
        -------
        float
            Mean amplitude fidelity on test set.
        """
        self.model.eval()
        with torch.no_grad():
            if self.scaler is not None:
                with torch.amp.autocast("cuda", dtype=torch.float32):
                    pred_test = self.model(i_test)
            else:
                pred_test = self.model(i_test)
            fid = amplitude_fidelity(u_test, pred_test).mean().item()
        return fid


class TrainingPipeline:
    """High-level training pipeline with physics-informed initialization,
    curriculum learning, crosstalk anomaly detection, and checkpointing.

    Orchestrates the full calibration workflow for photonic processors:
    - Physics-informed parameter initialization from analytical decomposition
    - Learning rate range test for optimal LR selection
    - Epoch training with periodic evaluation and curriculum learning
    - Crosstalk anomaly detection with hysteresis-based repair
    - Escape mechanism for stagnation recovery
    - Checkpoint save/load for resumable training

    Attributes
    ----------
    trainer : Trainer
        Training loop instance.
    config : TrainingConfig
        Training hyperparameters.
    best_overall_fidelity : float
        Best test fidelity achieved.
    best_weights : OrderedDict or None
        CPU state dict of best model weights.
    loss_history : dict
        Training loss history with epochs.
    eval_history : dict
        Evaluation history (epoch, train/test fidelity, LR).
    xtalk_history : dict
        Crosstalk repair history (epoch, count of ill elements).
    xtalk_manager : CrosstalkManager
        Crosstalk anomaly detector.

    Methods
    -------
    run
        Execute full training pipeline.
    _physics_informed_init
        Initialize parameters using analytical decomposition.
    _repair_crosstalk
        Detect and repair anomalous crosstalk coefficients.
    _set_seeds
        Set random seeds for reproducibility.
    _save_checkpoint
        Save training checkpoint to disk.
    _load_checkpoint
        Load training checkpoint from disk.
    plot_training_results
        Plot training metrics and crosstalk repairs.
    """

    def __init__(self, trainer: Trainer, config: TrainingConfig):
        self.trainer = trainer
        self.config = config
        self.best_overall_fidelity = -1.0
        self.best_weights = None
        self.loss_history = {"epoch": [], "loss": []}
        self.eval_history = {"epoch": [], "fid_train": [], "fid_test": [], "lr": []}
        self.xtalk_history = {"epoch": [], "n_ill": []}
        self.xtalk_manager = CrosstalkManager()
        self._checkpoint_path = pathlib.Path(config.checkpoint_dir)
        self._checkpoint_path.mkdir(parents=True, exist_ok=True)

    def run(self, train_data, test_data, resume_from: str | None = None, data_filepath: str | None = None):
        """Execute full training pipeline with physics-informed initialization.

        Parameters
        ----------
        train_data : tuple[torch.Tensor, torch.Tensor]
            Training data as (i_train, u_train) where:
            - i_train: currents of shape (B_train, P)
            - u_train: target amplitudes of shape (B_train, N, N)
        test_data : tuple[torch.Tensor, torch.Tensor]
            Test data as (i_test, u_test) with same shapes.
        resume_from : str, optional
            Path to checkpoint file for resuming training.
        data_filepath : str, optional
            Path to dataset file for loading theoretical unitaries during
            physics-informed initialization.

        Returns
        -------
        tuple
            (success, epochs_run, best_fidelity) where:
            - success: True if target fidelity reached, False otherwise
            - epochs_run: number of epochs completed
            - best_fidelity: highest test fidelity achieved
        """
        i_train, u_train = train_data
        i_test, u_test = test_data

        # Set seeds for reproducibility
        self._set_seeds(self.config.seed)

        # Resume from checkpoint if provided
        start_epoch = 0
        if resume_from:
            start_epoch = self._load_checkpoint(resume_from)
            print(f"Resumed from epoch {start_epoch}")

        # Physics-informed initialization (replaces random reinit)
        self._physics_informed_init(i_train, u_train, data_filepath)

        # LR Finder
        print(" Running LR Finder ".center(120, '-'))
        opt_lr = lr_finder(
            model=self.trainer.model,
            optimizer=self.trainer.optimizer,
            criterion=self.trainer.criterion,
            i_train=i_train,
            u_target_train=u_train,
            init_lr=1e-7,
            max_lr=0.1,
            steps=50,
            plot_result=False,
        )
        # Enforce minimum LR floor (1e-3) since L-BFGS refinement may leave model in flat region
        opt_lr = max(opt_lr, 1e-3)
        print(f"Optimal LR: {opt_lr:.2e} (floored at 1e-3)")
        self.trainer.init_optimizer(opt_lr)

        # Training loop
        best_loss = float('inf')
        epochs_no_improve = 0
        escape_attempts = 0
        nl_frozen = True
        sigma_frozen = True

        start_time = time.perf_counter()

        for epoch in range(start_epoch + 1, self.config.max_epochs + 1):
            loss = self.trainer.train_one_epoch(i_train, u_train)

            # Stagnation tracking
            if loss < best_loss * (1.0 - self.config.min_loss_rel_delta):
                best_loss, epochs_no_improve = loss, 0
            else:
                epochs_no_improve += 1

            # Periodic crosstalk check (independent of evaluation)
            if self.config.xt_check_interval and epoch % self.config.xt_check_interval == 0:
                n_ill = self._repair_crosstalk()
                self.xtalk_history["epoch"].append(epoch)
                self.xtalk_history["n_ill"].append(n_ill)
                if n_ill > self.trainer.model.n_modes // 2:
                    print(f"XT FIX [periodic @ epoch {epoch}] - Found {n_ill} ill-elements in cross-talk matrix.")
                    epochs_no_improve = 0

            # Evaluation & curriculum learning
            if epoch % self.config.check_interval == 0 and epoch != 0:
                current_time = time.perf_counter()
                elapsed_time = current_time - start_time
                start_time = current_time

                fid_train = self.trainer.evaluate(i_train, u_train)
                fid_test = self.trainer.evaluate(i_test, u_test)

                current_lr = self.trainer.optimizer.param_groups[0]['lr']
                print(
                    f" Epoch {epoch:7d} |",
                    f"LR: {current_lr:.2e} |",
                    f"Train Fid: {fid_train:.5f} |",
                    f"Test Fid: {fid_test:.5f} |",
                    f"Loss: {loss:.2e} |",
                    f"Time/Epoch: {elapsed_time * 1000 / self.config.check_interval:3.2f} ms",
                )

                self.eval_history["epoch"].append(epoch)
                self.eval_history["fid_train"].append(fid_train)
                self.eval_history["fid_test"].append(fid_test)
                self.eval_history["lr"].append(current_lr)

                self.loss_history["epoch"].append(epoch)
                self.loss_history["loss"].append(loss)

                # Check target fidelity
                if fid_test >= self.config.target_fidelity:
                    print(f"\nTarget fidelity {self.config.target_fidelity} achieved at epoch {epoch}!")
                    self._save_checkpoint(epoch, is_best=True)
                    return True, epoch, fid_test

                # Track best fidelity
                if fid_test >= self.best_overall_fidelity:
                    self.best_overall_fidelity = fid_test
                    self.best_weights = state_dict_to_cpu(self.trainer.model)

                # Curriculum learning: non-linear factor
                # Unfreeze early if model was pre-trained with L-BFGS (high initial fidelity)
                nl_threshold = min(self.config.nl_unfreeze_fid, 0.80)
                if self.trainer.model.non_linear and fid_test > nl_threshold and nl_frozen:
                    print(
                        f" [ FID > {nl_threshold:.2f} ] - Unfreezing non-linear factors. ".center(120, '-')
                    )
                    self.trainer.model.nl_factor.requires_grad = True
                    nl_frozen = False

                # Curriculum learning: unbalanced beam splitters
                sigma_threshold = min(self.config.sigma_unfreeze_fid, 0.75)
                if (
                    self.trainer.model.unbalanced_beam_splitters
                    and fid_test > sigma_threshold
                    and sigma_frozen
                ):
                    print(
                        f" [ FID > {sigma_threshold:.2f} ] - Unfreezing splitting ratios. ".center(120, '-')
                    )
                    self.trainer.model.sigma.requires_grad = True
                    sigma_frozen = False

            # Checkpointing
            if epoch % self.config.checkpoint_interval == 0:
                self._save_checkpoint(epoch)

            # Pre-escape crosstalk check: if stagnating, check for anomalies without LR restart
            if epochs_no_improve == self.config.escape_patience // 2:
                n_ill = self._repair_crosstalk(restart_lr=None)
                if n_ill:
                    self.xtalk_history["epoch"].append(epoch)
                    self.xtalk_history["n_ill"].append(n_ill)
                    print(
                        f"XT CHECK [stagnation @ epoch {epoch}] -",
                        f"Found {n_ill} ill-elements in cross-talk matrix. Repaired without LR restart."
                    )
                    epochs_no_improve = 0  # Reset stagnation counter after repair

            # Escape logic
            if epochs_no_improve >= self.config.escape_patience:
                if escape_attempts >= self.config.max_escape_attempts:
                    print(f"\nMax escape attempts ({self.config.max_escape_attempts}) reached. Stopping.")
                    break

                n_ill = self._repair_crosstalk(restart_lr=opt_lr)
                self.xtalk_history["epoch"].append(epoch)
                self.xtalk_history["n_ill"].append(n_ill)
                if n_ill:
                    escape_attempts += 1
                    epochs_no_improve = 0
                    print(
                        f"XT FIX [escape {escape_attempts}/{self.config.max_escape_attempts} @ epoch {epoch}] -",
                        f"Found {n_ill} ill-elements in cross-talk matrix. Restarting LR to {opt_lr:.2e}.",
                    )
                else:
                    print(f"\nStagnation at epoch {epoch} but no crosstalk anomalies found. Stopping.")
                    break

        print(f"\nTraining completed. Best test fidelity: {self.best_overall_fidelity:.5f}")
        if self.best_weights is not None:
            self.trainer.model.load_state_dict(self.best_weights)
        return False, self.config.max_epochs, self.best_overall_fidelity

    def _physics_informed_init(self, i_train, u_train, data_filepath: str | None = None):
        """Physics-informed initialization using analytical decomposition on theoretical unitaries.

        Loads a reference unitary matrix (from data file or training sample), decomposes
        it to obtain target phases, and initializes model parameters:
        - static_phases: set to decomposed phases
        - xtalk: ideal diagonal matrix scaled for 2π phase shift at current_2pi
        - sigma: all set to π/4 (balanced)
        - nl_factor: zeroed and frozen

        Parameters
        ----------
        i_train : torch.Tensor
            Training currents of shape (B, P).
        u_train : torch.Tensor
            Training target amplitudes of shape (B, N, N).
        data_filepath : str, optional
            Path to pickle file containing 'u_the' key with theoretical unitaries.
            If None, falls back to first training sample.

        Returns
        -------
        None
            Modifies model parameters in-place.
        """
        print(" Physics-Informed Initialization ".center(120, '-'))
        model = self.trainer.model

        with torch.no_grad():
            # Try to load theoretical unitaries from data file for proper decomposition
            u_ref = None
            if data_filepath:
                try:
                    with open(data_filepath, "rb") as f:
                        data = pickle.load(f)
                        u_the = data["u_the"]  # Complex unitary matrices (batch)
                        # Use first sample which is guaranteed unitary, not the mean
                        u_ref = u_the[0]
                        u_ref = make_real_border(u_ref.unsqueeze(0))[0].squeeze(0)
                        print(f"  Loaded theoretical unitary from {data_filepath}")
                except Exception as e:
                    print(f"  Could not load theoretical unitaries: {e}")

            # Fallback: use a single sample from training data (amplitude-only after sinkhorn)
            if u_ref is None:
                u_ref = u_train[0]
                u_ref = make_real_border(u_ref.unsqueeze(0))[0].squeeze(0)
                print("  Using first training sample as reference (amplitude-only)")

            # Decompose to get target phases - use tolerance appropriate for data precision
            # Synthetic data is generated in float32, so unitarity error ~1e-6
            # Use 1e-5 to be safe regardless of model dtype
            decomp_tol = 1e-5
            try:
                phases_target = model.phases_from_U(u_ref, target_infidelity=decomp_tol)
                print(
                    f"  Decomposition successful (tol={decomp_tol:.0e}). Phase stats: mean={phases_target.mean():.3f}, std={phases_target.std():.3f}"
                )

                # Batch-aware initialization: adjust static_phases for mean current
                # phases = static_phases + I² @ xtalk_diag
                # We want static_phases ≈ phases_target - mean(I²) @ xtalk_diag
                with torch.no_grad():
                    I2_mean = (i_train**2).mean(dim=0)  # (P,)
                    # Ideal diagonal xtalk
                    xtalk_diag = torch.full((model.n_phases,), 2 * torch.pi / (self.config.current_2pi**2),
                                           device=model.device, dtype=model.dtype)
                    xtalk_diag *= model.xtalk_mask.diagonal().to(model.dtype)
                    phase_correction = I2_mean * xtalk_diag

                ideal_xtalk = torch.eye(model.n_phases, device=model.device, dtype=model.dtype)
                ideal_xtalk *= model.xtalk_mask.to(model.dtype)
                ideal_xtalk *= 2 * torch.pi / (self.config.current_2pi**2)

                model.static_phases.copy_(phases_target - phase_correction)
                model.xtalk.copy_(ideal_xtalk)

                # Reset other params
                model.sigma.fill_(torch.pi / 4)
                model.M = model._compute_mixing_layer()
                if model.unbalanced_beam_splitters:
                    model.sigma.requires_grad = False
                if model.non_linear:
                    model.nl_factor.zero_()
                    model.nl_factor.requires_grad = False

                apply_constraints(model)
                print("  Physics-informed init complete (batch-aware).")
            except Exception as e:
                print(f"  Decomposition failed ({e}), falling back to random init.")
                reinitialize_model_parameters(model, self.config.current_2pi)

    def _repair_crosstalk(self, restart_lr: float | None = None) -> int:
        """Detect and repair anomalous cross-talk coefficients.

        Uses CrosstalkManager to analyze per-row crosstalk statistics and reset
        anomalous entries with hysteresis tracking. Optionally reinitializes
        optimizer with a new learning rate.

        Parameters
        ----------
        restart_lr : float, optional
            If provided and anomalies are found, reinitialize optimizer with
            this learning rate.

        Returns
        -------
        int
            Number of confirmed anomalous elements that were reset.
        """
        model = self.trainer.model
        bad_diag, bad_off, row_medians = self.xtalk_manager.analyze_anomalies(model)
        n_ill = self.xtalk_manager.reset_anomalies(model, bad_diag, bad_off, row_medians)
        if n_ill and restart_lr is not None:
            self.trainer.init_optimizer(restart_lr)
        return n_ill

    def _set_seeds(self, seed: int):
        """Set random seeds for reproducibility.

        Parameters
        ----------
        seed : int
            Random seed value.

        Returns
        -------
        None
        """
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save training checkpoint to CPU.

        Serializes model state, optimizer, scheduler, best fidelity, best weights,
        and all history dictionaries to a pickle file.

        Parameters
        ----------
        epoch : int
            Current epoch number.
        is_best : bool, optional
            If True, saves as 'checkpoint_best.pkl', otherwise uses epoch number.

        Returns
        -------
        None
        """
        checkpoint = {
            "epoch": epoch,
            "model_state": state_dict_to_cpu(self.trainer.model),
            "optimizer_state": self.trainer.optimizer.state_dict(),
            "scheduler_state": self.trainer.scheduler.state_dict(),
            "best_fidelity": self.best_overall_fidelity,
            "best_weights": self.best_weights,
            "loss_history": self.loss_history,
            "eval_history": self.eval_history,
            "xtalk_history": self.xtalk_history,
            "config": self.config,
        }
        if is_best:
            path = self._checkpoint_path / "checkpoint_best.pkl"
        else:
            path = self._checkpoint_path / f"checkpoint_epoch_{epoch}.pkl"
        with open(path, "wb") as f:
            pickle.dump(checkpoint, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  Checkpoint saved: {path}")

    def _load_checkpoint(self, path: str) -> int:
        """Load training checkpoint from disk.

        Restores model state, optimizer, scheduler, best fidelity, best weights,
        and all history dictionaries. Also recomputes the mixing layer matrix.

        Parameters
        ----------
        path : str
            Path to checkpoint pickle file.

        Returns
        -------
        int
            Epoch number from the checkpoint.
        """
        with open(path, "rb") as f:
            checkpoint = pickle.load(f)

        self.trainer.model.load_state_dict(checkpoint["model_state"])
        self.trainer.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.trainer.scheduler.load_state_dict(checkpoint["scheduler_state"])
        self.best_overall_fidelity = checkpoint["best_fidelity"]
        self.best_weights = checkpoint["best_weights"]
        self.loss_history = checkpoint["loss_history"]
        self.eval_history = checkpoint["eval_history"]
        self.xtalk_history = checkpoint.get("xtalk_history", {"epoch": [], "n_ill": []})

        # Restore M matrix
        self.trainer.model.M = self.trainer.model._compute_mixing_layer()
        self.trainer.model._M_key = None

        return checkpoint["epoch"]

    def plot_training_results(self, save_path: str | None = None, show: bool = False) -> plt.Figure:
        """Plot training loss, fidelity curves, learning rate, and crosstalk repairs.

        Creates a 3-panel figure:
        1. Fidelity: train/test fidelity with target fidelity line
        2. Loss: training loss (log scale) with learning rate on secondary axis
        3. Crosstalk repairs: bar chart of ill elements fixed per epoch

        Parameters
        ----------
        save_path : str, optional
            Path to save the figure. If None, does not save.
        show : bool, optional
            If True, displays the figure interactively.

        Returns
        -------
        matplotlib.figure.Figure
            The created figure object.

        Raises
        ------
        ValueError
            If no training history exists (run() not called).
        """
        if not self.loss_history["epoch"]:
            raise ValueError("No training history found. Run run() first.")

        ev, lh, xh = self.eval_history, self.loss_history, self.xtalk_history
        fig, (ax_fid, ax_loss, ax_xt) = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

        # Fidelity panel
        ax_fid.plot(ev["epoch"], ev["fid_train"], label="Train fidelity")
        ax_fid.plot(ev["epoch"], ev["fid_test"], label="Test fidelity")
        ax_fid.axhline(self.config.target_fidelity, color="r", linestyle="--", label="Target")
        ax_fid.set_ylabel("Fidelity")
        ax_fid.grid(True, alpha=0.3)
        ax_fid.legend(loc="lower right")

        # Loss panel (log scale) with learning rate on a secondary axis
        ax_loss.semilogy(lh["epoch"], lh["loss"], color="tab:orange", label="Loss")
        ax_loss.set_ylabel("Loss (log scale)")
        ax_loss.grid(True, alpha=0.3)

        ax_lr = ax_loss.twinx()
        ax_lr.semilogy(ev["epoch"], ev["lr"], color="tab:green", linestyle=":", label="Learning rate")
        ax_lr.set_ylabel("Learning rate (log scale)")

        lines, labels = ax_loss.get_legend_handles_labels()
        lines2, labels2 = ax_lr.get_legend_handles_labels()
        ax_loss.legend(lines + lines2, labels + labels2, loc="upper right")

        # Crosstalk repair panel
        if xh["epoch"]:
            ax_xt.bar(xh["epoch"], xh["n_ill"], width=self.config.xt_check_interval * 0.8, alpha=0.7, color="tab:red")
            ax_xt.set_ylabel("Ill elements fixed")
            ax_xt.set_xlabel("Epoch")
            ax_xt.grid(True, alpha=0.3)
        else:
            ax_xt.text(0.5, 0.5, "No crosstalk repairs", ha='center', va='center', transform=ax_xt.transAxes)
            ax_xt.set_ylabel("Ill elements fixed")
            ax_xt.set_xlabel("Epoch")

        fig.suptitle("Training Results")
        fig.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150)

        if show:
            plt.show()
        return fig


def load_data(
    data_filepath: str | pathlib.Path,
    train_ratio: float = 0.8,
    device: str | torch.device | None = None,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Load and preprocess experimental calibration data from disk.

    Loads a pickle file containing theoretical unitaries (u_the), experimental
    power matrices (u_exp), and current configurations. Splits into train/test
    sets and applies preprocessing:
    - Theoretical unitaries: make_real_border for phase consistency
    - Experimental power: Sinkhorn normalization + sqrt for amplitude targets
    - Computes baseline fidelity between theoretical and experimental amplitudes

    Parameters
    ----------
    data_filepath : str or pathlib.Path
        Path to pickle file with keys 'u_the', 'u_exp', 'currents'.
    train_ratio : float, optional
        Fraction of data for training (rest for test). Default is 0.8.
    device : str or torch.device, optional
        Target device for returned tensors. Default is model default device.

    Returns
    -------
    tuple
        ((i_train, u_train), (i_test, u_test)) where:
        - i_train: training currents (B_train, P)
        - u_train: training target amplitudes (B_train, N, N)
        - i_test: test currents (B_test, P)
        - u_test: test target amplitudes (B_test, N, N)
    """
    print(f"Loading external experimental data from {data_filepath}...")
    with open(data_filepath, "rb") as f:
        data = pickle.load(f)
        u_th = data["u_the"]
        u_exp = data["u_exp"]
        currents = data["currents"]

    total_samples = len(currents)
    n_train = int(total_samples * train_ratio)
    n_test = total_samples - n_train
    print(f"Total Samples: {total_samples} (Train: {n_train}, Test: {n_test}).")

    u_th, *_ = make_real_border(u_th)
    u_exp = torch.sqrt(sinkhorn(u_exp)[0]).abs()
    print(f"Fidelity baseline before training: {amplitude_fidelity(u_th.abs(), u_exp).mean():.4f}.\n")

    return (
        (currents[:n_train].to(device), u_exp[:n_train].to(device)),
        (currents[n_train:].to(device), u_exp[n_train:].to(device)),
    )


if __name__ == "__main__":
    from calippo.models import Bell, Clements
    from calippo.tools import get_device

    # Use the GPU if CUDA is available, otherwise fall back to the CPU
    device = get_device()
    if device.type == "cuda":
        print(f"Using device: {device} ({torch.cuda.get_device_name(device)})")
    else:
        print(f"Using device: {device}")

    # Paths
    root_dir = pathlib.Path(__file__).resolve().parents[2]
    data_dir = root_dir / "data" / "synthetic_datasets"
    cal_dir = root_dir / "data" / "synthetic_calibrations"
    cal_dir.mkdir(parents=True, exist_ok=True)

    # Test on 6 and 8 modes
    for n_modes in [12]:
        for arch in ["bell"]:
            print(f"\n{'='*60}")
            print(f" Testing {arch.upper()} N={n_modes} ".center(60, '='))
            print(f"{'='*60}\n")

            datapath = data_dir / f"{arch}_{n_modes}modes_random_data.pkl"
            if not datapath.exists():
                print(f"Data not found: {datapath}, skipping.")
                continue

            mesh_cls = Bell if arch == "bell" else Clements
            processor = mesh_cls(
                n_modes=n_modes,
                non_linear=True,
                unbalanced_beam_splitters=True,
                device=device,
                dtype=torch.float32,
            )
            cfg = TrainingConfig(
                # max_epochs=2000,  # quick test
                # target_fidelity=0.995,
                # check_interval=100,
                # xt_check_interval=500,
                # seed=42,
            )

            train_bundle, test_bundle = load_data(
                data_filepath=datapath,
                train_ratio=cfg.train_ratio,
                device=device,
            )

            trainer = Trainer(processor, cfg)
            pipeline = TrainingPipeline(trainer, cfg)
            try:
                success, epochs, best_fid = pipeline.run(train_bundle, test_bundle, data_filepath=str(datapath))
            except KeyboardInterrupt:
                print("Ctrl-C program interrupted.\n")

            # Export best model weights
            val = f"{pipeline.best_overall_fidelity:.4f}".replace(".", "_")
            prefix = datapath.stem.replace("_random_data", "")
            cal_out_path = cal_dir / f"{prefix}_calibrated_F{val}.pkl"
            processor.export_calibration(cal_out_path, state_dict=pipeline.best_weights)

            # Plot training results
            pipeline.plot_training_results(save_path=f"train_results_{arch}_{n_modes}.png")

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

from __future__ import annotations

import math
import pathlib
import pickle
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import torch

if TYPE_CHECKING:
    from calippo.models.base import Mesh

from calippo.tools import amplitude_fidelity
from calippo.train_logger import Log, TrainMetrics
from calippo.dataloader import DataLoader


@dataclass
class TrainingHyperparams:
    """Core training hyperparameters."""

    train_ratio: float = 0.8
    current_2pi: float = 10.0
    target_fidelity: float = 0.99999
    max_epochs: int = 500_000
    check_interval: int = 25
    initial_lr: float = 1e-7
    lr_scheduler_patience: int = 200
    lr_scheduler_factor: float = 0.5
    min_lr: float = 1e-6
    verbose: bool = False
    device: torch.device | str | None = None


@dataclass
class CheckpointConfig:
    """Checkpointing configuration."""

    checkpoint_interval: int = 300
    checkpoint_dir: str = "checkpoints/"
    min_checkpoint_epoch: int = 200
    min_checkpoint_fidelity: float = 0.95
    checkpoint_keep_last: int = 5


@dataclass
class EscapeConfig:
    """Stagnation and escape configuration."""

    escape_patience: int = 100
    max_escape_attempts: int = 20
    min_loss_rel_delta: float = 0.01
    loss_ref_scale: float = 1e-3
    xt_check_interval: int = 75
    xt_early_epoch_threshold: int = 1000
    xt_early_check_divisor: int = 9
    xt_log_threshold_modes_divisor: int = 2
    escape_lr_reduction: float = 0.5
    min_lr_escape_limit: int = 3
    loss_plateau_patience: int = 20
    min_lr_threshold_mult: float = 1.01


@dataclass
class CurriculumConfig:
    """Curriculum learning configuration."""

    curriculum_nl_fidelity: float = 0.99
    curriculum_sigma_fidelity: float = 0.98


@dataclass
class OverfitConfig:
    """Overfitting detection configuration."""

    overfit_patience: int = 5
    overfit_tol: float = 1e-6


@dataclass
class LRFinderConfig:
    """LR finder configuration."""

    lr_finder_skip_params: int = 5000
    lr_finder_small_batch_params: int = 2500
    lr_finder_large_batch: int = 256
    lr_finder_small_batch: int = 512
    lr_finder_large_steps: int = 20
    lr_finder_small_steps: int = 30
    lr_finder_max_lr: float = 1.0


@dataclass
class ScalingConfig:
    """n_modes-adaptive scaling references."""

    n_modes: int | None = None
    lr_ref_n_modes: int = 6
    lr_ref_params: int = 200
    lr_ref_batch: int = 640
    lr_ref_base: float = 1.48e-3
    batch_ref_params: int = 178
    batch_ref_size: int = 1000


@dataclass
class ReproConfig:
    """Reproducibility configuration."""

    seed: int = 42
    batch_size: int | None = None
    accumulation_steps: int = 1


@dataclass
class TrainingConfig:
    """Aggregate training configuration composed of focused sub-configs.

    This is the main config object passed to TrainingPipeline. It provides
    dot-access to all sub-config fields for backward compatibility.
    """

    hyperparams: TrainingHyperparams = field(default_factory=TrainingHyperparams)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    escape: EscapeConfig = field(default_factory=EscapeConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    overfit: OverfitConfig = field(default_factory=OverfitConfig)
    lr_finder: LRFinderConfig = field(default_factory=LRFinderConfig)
    scaling: ScalingConfig = field(default_factory=ScalingConfig)
    repro: ReproConfig = field(default_factory=ReproConfig)

    # Backward-compat flat access
    def __getattr__(self, name: str):
        # Use object.__getattribute__ to avoid recursion on sub-config fields
        for sub_name in (
            "hyperparams",
            "checkpoint",
            "escape",
            "curriculum",
            "overfit",
            "lr_finder",
            "scaling",
            "repro",
        ):
            sub = object.__getattribute__(self, sub_name)
            if hasattr(sub, name):
                return getattr(sub, name)
        raise AttributeError(f"'TrainingConfig' has no attribute '{name}'")

    def __setattr__(self, name: str, value):
        # Allow setting sub-configs directly
        if name in (
            "hyperparams",
            "checkpoint",
            "escape",
            "curriculum",
            "overfit",
            "lr_finder",
            "scaling",
            "repro",
        ):
            super().__setattr__(name, value)
        else:
            # Try to set on sub-configs
            for sub_name in (
                "hyperparams",
                "checkpoint",
                "escape",
                "curriculum",
                "overfit",
                "lr_finder",
                "scaling",
                "repro",
            ):
                sub = object.__getattribute__(self, sub_name)
                if hasattr(sub, name):
                    setattr(sub, name, value)
                    return
            super().__setattr__(name, value)


def apply_constraints(model: Mesh) -> None:
    """Apply physical constraints to model parameters in-place.

    Enforces non-negativity of cross-talk elements (respecting sign structure)
    and non-linear factors.

    Parameters
    ----------
    model : Mesh
        Photonic processor model to constrain.
    """
    # in-line updates
    with torch.no_grad():
        model.xtalk.abs_().mul_(model.xtalk_sign)  # type: ignore[arg-type]
        if model.non_linear:  # for a linear model nl_factor is identically zero
            model.nl_factor.abs_()


def state_dict_to_cpu(model: Mesh) -> dict[str, torch.Tensor]:
    """Create a detached CPU copy of the model state_dict.

    Keeping checkpoints on the CPU makes the saved pickle loadable on machines
    without CUDA, and does not hold GPU memory. `load_state_dict` copies the
    tensors back onto whatever device the model lives on.

    Parameters
    ----------
    model : Mesh
        Photonic processor model.

    Returns
    -------
    dict[str, torch.Tensor]
        State dictionary with all tensors on CPU.
    """
    sd = model.state_dict()
    return type(sd)((k, v.detach().cpu().clone()) for k, v in sd.items())


def lr_finder(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    i_train: torch.Tensor,
    u_target_train: torch.Tensor,
    init_lr: float = 1e-7,
    max_lr: float = 1.0,
    steps: int = 30,
) -> float:
    """Classic LR range test (Smith method): ramp LR exponentially from init_lr to max_lr
    over steps, return LR at steepest descent before noise onset.

    Model/optimizer state is restored before returning (non-destructive).

    Parameters
    ----------
    model : torch.nn.Module
    optimizer : torch.optim.Optimizer
    criterion : loss function
    i_train : input currents tensor
    u_target_train : target unitary magnitudes
    init_lr : starting LR
    max_lr : max LR
    steps : number of LR steps (default 30)

    Returns
    -------
    float : optimal LR found
    """
    # Save state efficiently (no deepcopy)
    initial_state = {k: v.clone() for k, v in model.state_dict().items()}
    initial_optim_state = optimizer.state_dict()
    # Deep clone the optimizer state (including momentum buffers)
    initial_optim_state = {
        "state": {
            k: {
                sk: sv.clone() if isinstance(sv, torch.Tensor) else sv
                for sk, sv in v.items()
            }
            for k, v in initial_optim_state["state"].items()
        },
        "param_groups": [
            {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in pg.items()}
            for pg in initial_optim_state["param_groups"]
        ],
    }

    # Ramp ALL param groups proportionally
    mult = (max_lr / init_lr) ** (1 / steps)

    lrs = []
    losses = []
    best_loss = math.inf

    model.train()
    # Progress bar - match Log.info indentation (no tag, just spacing)
    bar_width = 30
    for step in range(steps):
        pct = (step + 1) / steps
        filled = int(bar_width * pct)
        bar = "█" * filled + "░" * (bar_width - filled)
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"\r{' ' * 12}LR finder: [{bar}] {pct * 100:5.1f}%  lr={current_lr:.2e}",
            end="",
            flush=True,
        )

        optimizer.zero_grad()
        loss = criterion(model(i_train), u_target_train)
        loss_val = loss.item()

        if loss_val > 10 * best_loss or torch.isnan(loss):
            print()  # Newline after early exit
            break

        best_loss = min(best_loss, loss_val)

        loss.backward()
        optimizer.step()
        apply_constraints(model)  # type: ignore[arg-type]

        lrs.append(optimizer.param_groups[0]["lr"])
        losses.append(loss_val)
        for pg in optimizer.param_groups:
            pg["lr"] *= mult
    print()  # Final newline

    loss_grads = np.gradient(losses)
    rising = np.flatnonzero(loss_grads[5:] > 0)
    noise_idx = int(rising[0]) + 5 if rising.size else len(losses) - 1
    steepest_idx = 0 if noise_idx < 2 else int(np.argmin(loss_grads[:noise_idx]))

    optimal_lr = lrs[steepest_idx]

    # Restore model state (parameters + buffers)
    model.load_state_dict(initial_state)
    # M is a non-persistent buffer, recompute from sigma (unchanged during LR finder)
    model.M = model._compute_mixing_layer()  # type: ignore[assignment]

    # Restore full optimizer state (including momentum buffers)
    optimizer.load_state_dict(initial_optim_state)

    return optimal_lr


def estimate_lr_batch_references(
    model,
    i_train: torch.Tensor,
    u_train: torch.Tensor,
    probe_steps: int = 10,
    probe_batch: int = 128,
) -> tuple[float, int]:
    """Estimate reference LR and batch size from model/data using gradient probes.

    This avoids hardcoded reference values by measuring:
    - Gradient norm scale (for LR reference)
    - Gradient noise scale (for batch size reference)

    Parameters
    ----------
    model : Mesh
        Photonic processor model.
    i_train : torch.Tensor
        Training input currents.
    u_train : torch.Tensor
        Training target unitaries.
    probe_steps : int, default=10
        Number of probe steps for gradient estimation.
    probe_batch : int, default=128
        Batch size for probe (small for speed).

    Returns
    -------
    tuple[float, int]
        (lr_ref_base, batch_ref_size) - base LR for static_phases group at 1k params,
        and reference batch size at 1k params.
    """
    n_params = model.training_parameters
    criterion = torch.nn.MSELoss()

    # Use a small probe batch
    probe_n = min(probe_batch, len(i_train))
    i_probe = i_train[:probe_n]
    u_probe = u_train[:probe_n]

    # Temporarily enable all params for gradient probe
    orig_requires_grad = {}
    for name, param in model.named_parameters():
        orig_requires_grad[name] = param.requires_grad
        param.requires_grad = True

    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)  # dummy LR

    grad_norms = []
    grad_vars = []

    for _ in range(probe_steps):
        optimizer.zero_grad()
        pred = model(i_probe)
        loss = criterion(pred, u_probe)
        loss.backward()

        # Collect gradient stats for static_phases (base group)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name == "static_phases" and param.grad is not None:
                    g = param.grad.flatten()
                    grad_norms.append(g.norm().item())
                    grad_vars.append(g.var().item())
                    break

    # Restore requires_grad
    for name, param in model.named_parameters():
        param.requires_grad = orig_requires_grad.get(name, False)

    if not grad_norms:
        # Fallback to defaults
        return 1.48e-3, 1000

    # Estimate Lipschitz constant from gradient norm
    # LR ~ 1 / L where L ~ avg_grad_norm / loss_scale
    avg_grad_norm = np.mean(grad_norms)
    loss_scale = criterion(model(i_probe), u_probe).item()
    L_est = avg_grad_norm / max(loss_scale, 1e-8)
    lr_ref_base = 1.0 / max(L_est * 10, 1e-3)  # conservative factor

    # Estimate gradient noise scale: B_opt ~ (grad_var / grad_mean^2) * |g|
    # Simplified: noise_scale = variance / mean^2
    avg_grad_var = np.mean(grad_vars)
    noise_scale = avg_grad_var / max(avg_grad_norm**2, 1e-12)
    # Batch ref scales with noise_scale * n_params (empirical)
    batch_ref_size = int(1000 * noise_scale * (n_params / 1000))

    # Clamp to reasonable ranges
    lr_ref_base = float(np.clip(lr_ref_base, 1e-4, 1e-1))
    batch_ref_size = int(np.clip(batch_ref_size, 100, 5000))

    return lr_ref_base, batch_ref_size


def reinitialize_model_parameters(model, current_2pi: float) -> None:
    """Reinitializes photonic processor static phases randomly in [0, 2π) and resets
    the cross-talk matrix to ideal diagonal coupling, applying structural masks.
    Sigma is set to π/4 everywhere.
    """
    with torch.no_grad():
        # Random uniform phases in [0, 2π) to explore diverse basins
        random_phases = (
            torch.rand(
                model.n_phases, device=model.device, dtype=model.static_phases.dtype
            )
            * 2
            * torch.pi
        )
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
    DIAG_TOLERANCE = (
        0.50  # max deviation of a diagonal entry from the reference diagonal
    )
    OFFDIAG_LIMIT = (
        0.30  # max off-diagonal entry, as a fraction of the reference diagonal
    )
    OFFDIAG_RESET = 0.10  # value an offending off-diagonal is reset to

    @staticmethod
    def analyze_anomalies(model):
        with torch.no_grad():
            used = model.xtalk_mask.bool()
            diag_used = used.diagonal()
            diag = model.xtalk.diagonal().abs()
            ref_diag = (
                diag[diag_used].median().clamp_min(1e-8)
                if diag_used.any()
                else diag.new_tensor(1e-8)
            )
            bad_diag = diag_used & (
                (diag - ref_diag).abs() > CrosstalkManager.DIAG_TOLERANCE * ref_diag
            )
            offdiag_used = used & ~torch.eye(
                used.shape[0], dtype=torch.bool, device=used.device
            )
            bad_off = offdiag_used & (
                model.xtalk.abs() > CrosstalkManager.OFFDIAG_LIMIT * ref_diag
            )
            return bad_diag, bad_off, ref_diag

    @staticmethod
    def reset_anomalies(model, bad_diag_mask, bad_offdiag_mask, ref_diag):
        with torch.no_grad():
            sign = model.xtalk_sign
            model.xtalk[bad_offdiag_mask] = (
                sign[bad_offdiag_mask] * CrosstalkManager.OFFDIAG_RESET * ref_diag
            )
            model.xtalk.diagonal()[bad_diag_mask] = (
                sign.diagonal()[bad_diag_mask] * ref_diag
            )

            sp_mask = bad_diag_mask & model.static_phases_mask.bool()
            n = sp_mask.sum().item()
            if n > 0:
                model.static_phases[sp_mask] = (
                    torch.rand(
                        n,
                        device=model.static_phases.device,
                        dtype=model.static_phases.dtype,
                    )
                    * 2
                    * torch.pi
                )


class Trainer:
    def __init__(self, model, config: TrainingConfig):
        self.model = model
        self.config = config
        self.criterion = torch.nn.MSELoss()
        self.optimizer = None
        self.scheduler = None

        self.init_optimizer(lr=1e-7)

    def init_optimizer(
        self,
        lr: float,
        use_fixed_lr: bool = False,
    ):
        """Initialize AdamW optimizer with per-parameter-group LR, WD, eps, and betas.

        Args:
            lr: Base learning rate (for static_phases group)
            use_fixed_lr: If True, no scheduler. If False, ReduceLROnPlateau.
        """
        n_modes = self.model.n_modes
        scale = math.sqrt(n_modes / 6)

        # Per-group config: LR mult, WD mult, eps mult, betas
        param_configs = {
            "static_phases": {
                "lr_mult": 1.0,
                "wd_mult": 1.0,
                "eps_mult": 1.0,
                "betas": (0.9, 0.999),
            },
            "xtalk": {
                "lr_mult": 0.1 * scale,
                "wd_mult": 0.1,
                "eps_mult": 1.0,
                "betas": (0.9, 0.999),
            },
            "nl_factor": {
                "lr_mult": 0.01 * scale,
                "wd_mult": 0.01,
                "eps_mult": 1.0,
                "betas": (0.95, 0.9999),
            },
            "sigma": {
                "lr_mult": 0.5,
                "wd_mult": 1.0,
                "eps_mult": 1.0,
                "betas": (0.9, 0.999),
            },
        }

        base_wd = 1e-4 * (6 / n_modes) ** 2
        base_eps = 1e-8 * (6 / n_modes)

        param_groups = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            cfg = param_configs.get(
                name,
                {
                    "lr_mult": 1.0,
                    "wd_mult": 1.0,
                    "eps_mult": 1.0,
                    "betas": (0.9, 0.999),
                },
            )
            param_groups.append(
                {
                    "params": [param],
                    "lr": lr * cfg["lr_mult"],
                    "weight_decay": base_wd * cfg["wd_mult"],
                    "eps": base_eps * cfg["eps_mult"],
                    "betas": cfg["betas"],
                    "name": name,
                }
            )

        if not param_groups:
            raise ValueError("No trainable parameters found")

        try:
            if self.model.device.type == "cuda":
                self.optimizer = torch.optim.AdamW(param_groups, fused=True)
            else:
                self.optimizer = torch.optim.AdamW(param_groups)
        except (RuntimeError, ValueError):
            self.optimizer = torch.optim.AdamW(param_groups)
        self.optimizer.state.clear()

        # if self.config.verbose:
        #     for pg in self.optimizer.param_groups:
        #         Log.info(f"Optimizer group '{pg.get('name', 'unnamed')}': lr={pg['lr']:.2e}, betas={pg['betas']}, wd={pg['weight_decay']:.2e}, eps={pg['eps']:.2e}")

        if use_fixed_lr:
            self.scheduler = None
        else:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                factor=self.config.lr_scheduler_factor,
                patience=self.config.lr_scheduler_patience,
            )

    def train_one_epoch(self, dataloader) -> float:
        if self.optimizer is None:
            raise ValueError("Set the optimizer before proceeding with training")

        self.model.train()
        accum_steps = getattr(self.config, "accumulation_steps", 1)
        total_loss = 0.0

        self.optimizer.zero_grad()
        for i in range(accum_steps):
            i_train, u_train = next(dataloader)
            pred = self.model(i_train)
            loss = self.criterion(pred, u_train) / accum_steps
            loss.backward()
            total_loss += loss.item() * accum_steps

        self.optimizer.step()
        apply_constraints(self.model)

        return total_loss

    def evaluate(self, i_test, u_test) -> float:
        self.model.eval()
        with torch.no_grad():
            pred_test = self.model(i_test)
            fid = amplitude_fidelity(u_test, pred_test).mean().item()
        return fid


class TrainingPipeline:
    def __init__(self, trainer: Trainer, config: TrainingConfig):
        self.trainer = trainer
        self.config = config
        self.best_overall_fidelity = -1.0
        self.best_weights = None
        self.loss_history = {"epoch": [], "loss": []}
        self.eval_history = {"epoch": [], "fid_train": [], "fid_test": [], "lr": []}
        self.xtalk_history = {"epoch": [], "n_ill": []}
        self._checkpoint_path = pathlib.Path(config.checkpoint_dir)
        self._checkpoint_path.mkdir(parents=True, exist_ok=True)

        # Checkpoint naming: include architecture and N for multi-run isolation
        model = self.trainer.model
        self._ckpt_arch = model.architecture.lower()
        self._ckpt_n = model.n_modes
        self._ckpt_prefix = f"{self._ckpt_arch}{self._ckpt_n}modes"

    def run(self, loader: DataLoader, resume_from: str | None = None):
        """Run training pipeline.

        Parameters
        ----------
        loader : DataLoader
            DataLoader instance from calippo.dataloader with train/test data.
        resume_from : str, optional
            Path to checkpoint file to resume from.
        """
        i_train, u_train = loader.get_full_train()
        i_test, u_test = loader.get_full_test()
        train_loader = loader.train

        # Set n_modes on config for n_modes-aware hyperparameters if not set
        if self.config.n_modes is None:
            self.config.n_modes = self.trainer.model.n_modes

        # Set seeds for reproducibility
        self._set_seeds(self.config.seed)

        # Resume from checkpoint if provided
        start_epoch = 0
        if resume_from:
            start_epoch = self._load_checkpoint(resume_from)
            Log.resume(start_epoch, 1)

        # If not resuming, do linear init and LR find
        if not resume_from:
            self._setup_training(loader, i_train, u_train)
        else:
            self._resume_training(loader, resume_from)

        periodic_fix = True
        nl_frozen = True
        sigma_frozen = True

        best_loss = None
        epochs_no_improve = 0
        escape_attempts = 0
        # Min-LR termination tracking
        consecutive_min_lr_escapes = 0
        evals_without_improvement_at_min_lr = 0
        best_fid_at_min_lr = -1.0
        epoch = -1
        start_time = time.perf_counter()

        for epoch in range(self.config.max_epochs):
            loss = self.trainer.train_one_epoch(train_loader)

            # Stagnation tracking
            best_loss, epochs_no_improve = self._update_stagnation_tracking(
                loss, best_loss, epochs_no_improve
            )

            xtci = self._get_xt_check_interval(epoch)
            if self.config.xt_check_interval and epoch % xtci == 0 and periodic_fix:
                n_ill = self._repair_crosstalk()
                if (
                    n_ill
                    > self.trainer.model.n_modes
                    // self.config.xt_log_threshold_modes_divisor
                    and xtci >= self.config.xt_check_interval
                ):
                    Log.xt_fix("periodic", n_ill)
                    epochs_no_improve = 0

            # Evaluation & curriculum learning
            if epoch % self.config.check_interval == 0 and epoch != 0:
                current_time = time.perf_counter()
                elapsed_time = current_time - start_time
                start_time = current_time

                fid_train = self.trainer.evaluate(i_train, u_train)
                fid_test = self.trainer.evaluate(i_test, u_test)
                self._last_fid_train = fid_train
                self._last_fid_test = fid_test

                self._log_epoch(epoch, fid_train, fid_test, loss, elapsed_time)

                # Step scheduler on validation loss
                if self.trainer.scheduler is not None:
                    self.trainer.scheduler.step(loss)
                    self._enforce_min_lr()

                # Check target fidelity
                if fid_test >= self.config.target_fidelity:
                    Log.target_reached(self.config.target_fidelity, epoch, fid_test)
                    self._save_checkpoint(epoch, is_best=True)
                    return True, epoch, fid_test

                # Track best fidelity
                if fid_test >= self.best_overall_fidelity:
                    self.best_overall_fidelity = fid_test
                    self.best_weights = state_dict_to_cpu(self.trainer.model)

                # Curriculum learning
                nl_frozen = self._maybe_unfreeze_nonlinear(fid_test, nl_frozen)
                sigma_frozen, periodic_fix = self._maybe_unfreeze_sigma(
                    fid_test, sigma_frozen, periodic_fix
                )

                # Checkpointing
                self._maybe_checkpoint(epoch, fid_test)

                # Overfitting detection
                if self._check_overfitting(fid_test, fid_train):
                    break

            # Escape Logic
            if epochs_no_improve >= self.config.escape_patience:
                (
                    escape_attempts,
                    epochs_no_improve,
                    consecutive_min_lr_escapes,
                    evals_without_improvement_at_min_lr,
                    best_fid_at_min_lr,
                    should_break,
                ) = self._handle_escape(
                    escape_attempts,
                    epochs_no_improve,
                    consecutive_min_lr_escapes,
                    evals_without_improvement_at_min_lr,
                    best_fid_at_min_lr,
                )
                if should_break:
                    break

        # Return final result if max_epochs reached - restore best weights first
        return self._finalize_training(i_train, u_train, i_test, u_test, epoch)

    # --- Helper methods for run() ---

    def _setup_training(self, loader, i_train, u_train):
        """Initial setup: linear init, LR finder, optimizer init."""
        # Re-init model for multi-start (add small noise to linear init)
        reinitialize_model_parameters(self.trainer.model, self.config.current_2pi)

        # Use batch size from DataLoader (already computed optimally)
        batch_size = loader.batch_size
        Log.info(f"Batch size    : {batch_size}")

        # Auto-set gradient accumulation for large models
        if self.config.accumulation_steps == 1:
            n_modes = self.trainer.model.n_modes
            if n_modes > 24:
                self.config.accumulation_steps = 4
            elif n_modes > 16:
                self.config.accumulation_steps = 2
        if self.config.accumulation_steps > 1:
            Log.info(
                f"Gradient accumulation: {self.config.accumulation_steps} steps (effective batch {batch_size * self.config.accumulation_steps})"
            )

        # Inline LR computation: base_lr ~ 1/sqrt(n_params), scaled by batch_size
        # Formula: lr = lr_ref_base * sqrt(lr_ref_params / n_params) * (batch_size / lr_ref_batch)
        n_params = self.trainer.model.training_parameters
        init_lr = (
            self.config.lr_ref_base
            * math.sqrt(self.config.lr_ref_params / n_params)
            * (batch_size / self.config.lr_ref_batch)
        )

        self.trainer.init_optimizer(init_lr)

        # Run LR range test
        opt_lr = self._run_lr_finder(i_train, u_train, init_lr, n_params)
        Log.lr_found(opt_lr)
        self._opt_lr = opt_lr  # Store for escape logic
        self.trainer.init_optimizer(opt_lr)
        Log.begin_training()

    def _resume_training(self, loader, resume_from: str):
        """Resume from checkpoint: extract base LR for escape logic."""
        with open(resume_from, "rb") as f:
            ckpt = pickle.load(f)
        ckpt_opt_state = ckpt.get("optimizer_state", {})
        if (
            ckpt_opt_state
            and "param_groups" in ckpt_opt_state
            and ckpt_opt_state["param_groups"]
        ):
            self._opt_lr = ckpt_opt_state["param_groups"][0].get(
                "lr", self.config.initial_lr
            )
        else:
            self._opt_lr = self.config.initial_lr

        batch_size = loader.batch_size
        Log.info(f"Training batch size: {batch_size}")

    def _run_lr_finder(self, i_train, u_train, init_lr: float, n_params: int) -> float:
        """Run LR range test (Smith method) or skip for large models."""
        if n_params > self.config.lr_finder_skip_params:
            Log.info(
                f"Skipping LR finder (large model: {n_params} params), using calculated LR"
            )
            return init_lr

        if n_params > self.config.lr_finder_small_batch_params:
            lr_finder_batch = min(self.config.lr_finder_large_batch, len(i_train))
            lr_finder_steps = self.config.lr_finder_large_steps
        else:
            lr_finder_batch = min(self.config.lr_finder_small_batch, len(i_train))
            lr_finder_steps = self.config.lr_finder_small_steps

        i_batch = i_train[:lr_finder_batch]
        u_batch = u_train[:lr_finder_batch]
        assert self.trainer.optimizer is not None
        Log.info("Computing optimal learning rate...")
        return lr_finder(
            model=self.trainer.model,
            optimizer=self.trainer.optimizer,
            criterion=self.trainer.criterion,
            i_train=i_batch,
            u_target_train=u_batch,
            init_lr=init_lr,
            max_lr=self.config.lr_finder_max_lr,
            steps=lr_finder_steps,
        )

    def _update_stagnation_tracking(
        self, loss: float, best_loss: float | None, epochs_no_improve: int
    ) -> tuple:
        """Update stagnation tracking with adaptive threshold."""
        if best_loss is None:
            return loss, 0
        adaptive_delta = self.config.min_loss_rel_delta * max(
            1.0, best_loss / self.config.loss_ref_scale
        )
        if loss < best_loss * (1.0 - adaptive_delta):
            return loss, 0
        return best_loss, epochs_no_improve + 1

    def _get_xt_check_interval(self, epoch: int) -> int:
        """Get cross-talk check interval (more frequent early in training)."""
        if epoch <= self.config.xt_early_epoch_threshold:
            return self.config.xt_check_interval // self.config.xt_early_check_divisor
        return self.config.xt_check_interval

    def _log_epoch(
        self,
        epoch: int,
        fid_train: float,
        fid_test: float,
        loss: float,
        elapsed_time: float,
    ):
        """Log epoch metrics and update history."""
        assert self.trainer.optimizer is not None
        current_lr = self.trainer.optimizer.param_groups[0]["lr"]
        Log.epoch(
            TrainMetrics(
                epoch=epoch,
                batch=0,
                train_fid=fid_train,
                test_fid=fid_test,
                loss=loss,
                time_per_epoch_ms=elapsed_time * 1000 / self.config.check_interval,
            )
        )
        self.eval_history["epoch"].append(epoch)
        self.eval_history["fid_train"].append(fid_train)
        self.eval_history["fid_test"].append(fid_test)
        self.eval_history["lr"].append(current_lr)
        self.loss_history["epoch"].append(epoch)
        self.loss_history["loss"].append(loss)

    def _enforce_min_lr(self):
        """Enforce minimum learning rate on all param groups."""
        if self.trainer.optimizer is None:
            return
        min_lr = getattr(self.config, "min_lr", 1e-6)
        for pg in self.trainer.optimizer.param_groups:
            if pg["lr"] < min_lr:
                pg["lr"] = min_lr

    def _maybe_unfreeze_nonlinear(self, fid_test: float, nl_frozen: bool) -> bool:
        """Unfreeze non-linear factor if fidelity threshold reached."""
        if (
            not self.trainer.model.non_linear
            or fid_test <= self.config.curriculum_nl_fidelity
            or not nl_frozen
        ):
            return nl_frozen
        Log.curriculum(
            "non-linear factors (unfreeze)", self.config.curriculum_nl_fidelity
        )
        self.trainer.model.nl_factor.requires_grad = True
        assert self.trainer.optimizer is not None
        self.trainer.init_optimizer(self.trainer.optimizer.param_groups[0]["lr"])
        return False

    def _maybe_unfreeze_sigma(
        self, fid_test: float, sigma_frozen: bool, periodic_fix: bool
    ) -> tuple:
        """Unfreeze beam splitters if fidelity threshold reached."""
        if (
            not self.trainer.model.unbalanced_beam_splitters
            or fid_test <= self.config.curriculum_sigma_fidelity
            or not sigma_frozen
        ):
            return sigma_frozen, periodic_fix
        Log.curriculum(
            "splitting ratios (unfreeze)", self.config.curriculum_sigma_fidelity
        )
        self.trainer.model.sigma.requires_grad = True
        assert self.trainer.optimizer is not None
        self.trainer.init_optimizer(self.trainer.optimizer.param_groups[0]["lr"])
        return False, False  # sigma_frozen=False, periodic_fix=False

    def _maybe_checkpoint(self, epoch: int, fid_test: float):
        """Save checkpoint if conditions met."""
        if epoch % self.config.checkpoint_interval == 0:
            if (
                epoch >= self.config.min_checkpoint_epoch
                and fid_test >= self.config.min_checkpoint_fidelity
            ):
                self._save_checkpoint(epoch, fid_test=fid_test)

    def _check_overfitting(self, fid_test: float, fid_train: float) -> bool:
        """Check for overfitting: val fid drops while train fid rises."""
        if not hasattr(self, "_prev_fid_test") or not hasattr(self, "_prev_fid_train"):
            self._prev_fid_test = fid_test
            self._prev_fid_train = fid_train
            return False

        tol = self.config.overfit_tol
        if (
            fid_test < self._prev_fid_test - tol
            and fid_train > self._prev_fid_train + tol
        ):
            self._overfit_counter = getattr(self, "_overfit_counter", 0) + 1
            if self._overfit_counter >= self.config.overfit_patience:
                Log.warn(
                    f"Overfitting detected: val fidelity dropped {self._overfit_counter} checks while train fidelity rose. Restoring best weights."
                )
                if self.best_weights is not None:
                    self.trainer.model.load_state_dict(self.best_weights)
                    self.trainer.model.M = self.trainer.model._compute_mixing_layer()  # type: ignore[assignment]
                return True
        else:
            self._overfit_counter = 0

        self._prev_fid_test = fid_test
        self._prev_fid_train = fid_train
        return False

    def _handle_escape(
        self,
        escape_attempts: int,
        epochs_no_improve: int,
        consecutive_min_lr_escapes: int,
        evals_without_improvement_at_min_lr: int,
        best_fid_at_min_lr: float,
    ) -> tuple:
        """Handle escape logic: cross-talk repair or LR reduction. Returns tuple with should_break flag."""
        if escape_attempts >= self.config.max_escape_attempts:
            Log.max_escapes()
            return (
                escape_attempts,
                epochs_no_improve,
                consecutive_min_lr_escapes,
                evals_without_improvement_at_min_lr,
                best_fid_at_min_lr,
                True,
            )

        # Check cross-talk matrix and repair anomalies
        n_ill = self._repair_crosstalk(restart_lr=self._opt_lr)
        if n_ill:
            escape_attempts += 1
            epochs_no_improve = 0
            Log.xt_fix(
                f"escape {escape_attempts}/{self.config.max_escape_attempts}", n_ill
            )
            return (
                escape_attempts,
                epochs_no_improve,
                consecutive_min_lr_escapes,
                evals_without_improvement_at_min_lr,
                best_fid_at_min_lr,
                False,
            )
        else:
            Log.no_anomalies()
            # No cross-talk anomalies - reduce LR
            escape_attempts += 1
            assert self.trainer.optimizer is not None
            for pg in self.trainer.optimizer.param_groups:
                pg["lr"] *= self.config.escape_lr_reduction
            epochs_no_improve = 0
            self._enforce_min_lr()
            current_lr = self.trainer.optimizer.param_groups[0]["lr"]
            Log.info(f"LR reduced to {current_lr:.2e} (no anomalies, fine-tuning)")

            # Min-LR termination tracking
            min_lr = getattr(self.config, "min_lr", 1e-6)
            if current_lr <= min_lr * self.config.min_lr_threshold_mult:
                consecutive_min_lr_escapes += 1
                fid_test = getattr(self, "_last_fid_test", -1.0)
                if fid_test > best_fid_at_min_lr:
                    best_fid_at_min_lr = fid_test
                    evals_without_improvement_at_min_lr = 0
                else:
                    evals_without_improvement_at_min_lr += 1

                if consecutive_min_lr_escapes >= self.config.min_lr_escape_limit:
                    Log.info(
                        f"Stopping: {consecutive_min_lr_escapes} consecutive escapes at min_lr"
                    )
                    return (
                        escape_attempts,
                        epochs_no_improve,
                        consecutive_min_lr_escapes,
                        evals_without_improvement_at_min_lr,
                        best_fid_at_min_lr,
                        True,
                    )
                elif (
                    evals_without_improvement_at_min_lr
                    >= self.config.loss_plateau_patience
                ):
                    Log.info(
                        f"Stopping: no fidelity improvement for {evals_without_improvement_at_min_lr} evals at min_lr"
                    )
                    return (
                        escape_attempts,
                        epochs_no_improve,
                        consecutive_min_lr_escapes,
                        evals_without_improvement_at_min_lr,
                        best_fid_at_min_lr,
                        True,
                    )
            else:
                consecutive_min_lr_escapes = 0
                evals_without_improvement_at_min_lr = 0
                best_fid_at_min_lr = -1.0

            return (
                escape_attempts,
                epochs_no_improve,
                consecutive_min_lr_escapes,
                evals_without_improvement_at_min_lr,
                best_fid_at_min_lr,
                False,
            )

    def _finalize_training(self, i_train, u_train, i_test, u_test, epoch: int) -> tuple:
        """Finalize training: restore best weights and return final metrics."""
        if self.best_weights is not None:
            self.trainer.model.load_state_dict(self.best_weights)
            self.trainer.model.M = self.trainer.model._compute_mixing_layer()  # type: ignore[assignment]
        fid_train = self.trainer.evaluate(i_train, u_train)
        fid_test = self.trainer.evaluate(i_test, u_test)
        final_epoch = epoch
        return False, final_epoch, fid_test

    def _repair_crosstalk(self, restart_lr: float | None = None) -> int:
        """Look for anomalous cross-talk coefficients and reset them (bad diagonals also get new random static
        phases). Returns the number of ill elements found, 0 meaning that nothing was touched.

        ``restart_lr``: if given, Adam is restarted from this learning rate (fresh moments and scheduler). The periodic
        check does not need it: the optimizer state is still valid, and restarting it costs more than it brings.
        """
        model = self.trainer.model
        bad_diag, bad_off, mean_diag = CrosstalkManager.analyze_anomalies(model)
        n_ill = int(bad_diag.sum() + bad_off.sum())
        if n_ill:
            CrosstalkManager.reset_anomalies(model, bad_diag, bad_off, mean_diag)
            if restart_lr is not None:
                # Always mini-batch: use restart_lr with scheduler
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
        import random

        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        # Ensure deterministic behavior on both CPU and CUDA
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # Use deterministic algorithms where possible (warn_only for ops without deterministic impl)
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except AttributeError:
            pass  # Older PyTorch versions

    def _save_checkpoint(
        self, epoch: int, is_best: bool = False, fid_test: float | None = None
    ):
        """Save training checkpoint to CPU.

        Serializes model state, optimizer, scheduler, best fidelity, best weights,
        and all history dictionaries to a pickle file.

        Parameters
        ----------
        epoch : int
            Current epoch number.
        is_best : bool, optional
            If True, saves as 'checkpoint_{arch}{N}modes_best.pkl'.
        fid_test : float, optional
            Current test fidelity (used for periodic checkpoint gating).

        Returns
        -------
        None
        """
        scheduler_state = (
            self.trainer.scheduler.state_dict()
            if self.trainer.scheduler is not None
            else None
        )
        # Save requires_grad state for all parameters to correctly restore optimizer param groups
        param_requires_grad = {
            name: param.requires_grad
            for name, param in self.trainer.model.named_parameters()
        }

        assert self.trainer.optimizer is not None
        checkpoint = {
            "epoch": epoch,
            "model_state": state_dict_to_cpu(self.trainer.model),
            "optimizer_state": self.trainer.optimizer.state_dict(),
            "scheduler_state": scheduler_state,
            "best_fidelity": self.best_overall_fidelity,
            "best_weights": self.best_weights,
            "loss_history": self.loss_history,
            "eval_history": self.eval_history,
            "xtalk_history": self.xtalk_history,
            "config": self.config,
            "param_requires_grad": param_requires_grad,
        }

        if is_best:
            path = self._checkpoint_path / f"checkpoint_{self._ckpt_prefix}_best.pkl"
        else:
            path = (
                self._checkpoint_path
                / f"checkpoint_{self._ckpt_prefix}_epoch_{epoch}.pkl"
            )
        with open(path, "wb") as f:
            pickle.dump(checkpoint, f, protocol=pickle.HIGHEST_PROTOCOL)
        Log.checkpoint(str(path))

        # Retention policy: delete old periodic checkpoints, keep only last N
        if not is_best:
            keep = self.config.checkpoint_keep_last
            if keep > 0:
                # Find all periodic checkpoints for this arch/N
                pattern = f"checkpoint_{self._ckpt_prefix}_epoch_*.pkl"
                checkpoints = sorted(
                    self._checkpoint_path.glob(pattern), key=lambda p: p.stat().st_mtime
                )
                for old_ckpt in checkpoints[:-keep]:
                    try:
                        old_ckpt.unlink()
                        Log.info(f"Deleted old checkpoint: {old_ckpt.name}")
                    except OSError:
                        pass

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

        # Restore requires_grad state for all parameters
        param_requires_grad = checkpoint.get("param_requires_grad", {})
        for name, param in self.trainer.model.named_parameters():
            if name in param_requires_grad:
                param.requires_grad = param_requires_grad[name]

        # Reinitialize optimizer with correct param groups before loading state
        # Extract base LR from checkpoint's optimizer state (first param group's LR / multiplier)
        ckpt_opt_state = checkpoint["optimizer_state"]
        if (
            ckpt_opt_state
            and "param_groups" in ckpt_opt_state
            and ckpt_opt_state["param_groups"]
        ):
            first_pg = ckpt_opt_state["param_groups"][0]
            base_lr = first_pg.get("lr", self.config.initial_lr)
            self.trainer.init_optimizer(base_lr)
        else:
            self.trainer.init_optimizer(self.config.initial_lr)

        assert self.trainer.optimizer is not None
        self.trainer.optimizer.load_state_dict(ckpt_opt_state)

        # Handle scheduler (may be None in Phase 2)
        scheduler_state = checkpoint.get("scheduler_state")
        if scheduler_state is not None and self.trainer.scheduler is not None:
            self.trainer.scheduler.load_state_dict(scheduler_state)

        self.best_overall_fidelity = checkpoint["best_fidelity"]
        self.best_weights = checkpoint["best_weights"]
        self.loss_history = checkpoint["loss_history"]
        self.eval_history = checkpoint["eval_history"]
        self.xtalk_history = checkpoint.get("xtalk_history", {"epoch": [], "n_ill": []})

        # Restore M matrix
        self.trainer.model.M = self.trainer.model._compute_mixing_layer()  # type: ignore[assignment]
        self.trainer.model._M_key = None

        return checkpoint["epoch"]

    def plot_training_results(
        self, save_path: str | None = None, show: bool = False
    ) -> matplotlib.figure.Figure:
        """
        Plot training loss, test and train fidelity, target fidelity, and learning rate.

        The figure has two panels sharing the epoch axis. The top panel shows train and
        test fidelity against the target fidelity, sampled every ``check_interval`` epochs.
        The bottom panel shows the per-epoch loss on a log scale, with the learning rate
        on a secondary log-scale axis.

        Args:
            save_path: Optional file path to save the figure, e.g. ``"training.png"``.
                The output format is inferred from the extension. If None, the figure
                is not saved.
            show: If True, display the figure with ``plt.show()``. Defaults to False so
                the method can be used in non-interactive environments.

        Returns:
            The matplotlib ``Figure`` object, which can be customized further or closed.

        Raises:
            ValueError: If no training history has been recorded. Call
                ``run()`` before plotting.
        """

        if not self.loss_history["epoch"]:
            raise ValueError("No training history found. Run run() first.")

        ev, lh = self.eval_history, self.loss_history
        fig, (ax_fid, ax_loss) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

        # Fidelity panel
        ax_fid.plot(ev["epoch"], ev["fid_train"], label="Train fidelity")
        ax_fid.plot(ev["epoch"], ev["fid_test"], label="Test fidelity")
        ax_fid.axhline(
            self.config.target_fidelity, color="r", linestyle="--", label="Target"
        )
        ax_fid.set_ylabel("Fidelity")
        ax_fid.grid(True, alpha=0.3)
        ax_fid.legend(loc="lower right")

        # Loss panel (log scale) with learning rate on a secondary axis
        ax_loss.semilogy(lh["epoch"], lh["loss"], color="tab:orange", label="Loss")
        ax_loss.set_ylabel("Loss (log scale)")
        ax_loss.set_xlabel("Global epoch")
        ax_loss.grid(True, alpha=0.3)

        ax_lr = ax_loss.twinx()
        ax_lr.semilogy(
            ev["epoch"],
            ev["lr"],
            color="tab:green",
            linestyle=":",
            label="Learning rate",
        )
        ax_lr.set_ylabel("Learning rate (log scale)")

        lines, labels = ax_loss.get_legend_handles_labels()
        lines2, labels2 = ax_lr.get_legend_handles_labels()
        ax_loss.legend(lines + lines2, labels + labels2, loc="upper right")

        fig.suptitle("Training Results")
        fig.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150)

        if show:
            plt.show()
        return fig

    def export_stats(
        self,
        save_path: str | pathlib.Path | None = None,
    ) -> dict:
        """Export all meaningful training statistics.

        Parameters
        ----------
        save_path : str or pathlib.Path, optional
            If provided, saves the stats as JSON to this path.

        Returns
        -------
        dict
            Dictionary containing all meaningful training statistics.

        Raises
        ------
        ValueError
            If no training has been run (no evaluation history).
        """
        if not self.eval_history["epoch"]:
            raise ValueError("No training history found. Run training first.")

        trainer = self.trainer
        model = trainer.model
        config = self.config

        # Model architecture info (from trainer.model)
        arch = model.architecture
        n_modes = model.n_modes
        n_phases = model.n_phases
        n_used = model.n_used_phases
        non_linear = model.non_linear
        unbalanced_bs = model.unbalanced_beam_splitters
        device = str(model.device)
        dtype = str(model.dtype).replace("torch.", "")
        total_params = model.training_parameters
        xtalk_nz = int(model.xtalk_mask.sum().item())

        # Training config (from self.config)
        stats = {
            # Architecture
            "architecture": arch,
            "n_modes": n_modes,
            "n_phases": n_phases,
            "n_used_phases": n_used,
            "non_linear": non_linear,
            "unbalanced_beam_splitters": unbalanced_bs,
            "device": device,
            "dtype": dtype,
            "total_trainable_params": total_params,
            "xtalk_nonzero_elements": xtalk_nz,
            # Training config
            "max_epochs": config.max_epochs,
            "check_interval": config.check_interval,
            "target_fidelity": config.target_fidelity,
            "initial_lr": config.initial_lr,
            "min_lr": config.min_lr,
            "lr_scheduler_factor": config.lr_scheduler_factor,
            "lr_scheduler_patience": config.lr_scheduler_patience,
            "escape_patience": config.escape_patience,
            "max_escape_attempts": config.max_escape_attempts,
            "min_loss_rel_delta": config.min_loss_rel_delta,
            "xt_check_interval": config.xt_check_interval,
            "overfit_patience": config.overfit_patience,
            "batch_size": config.batch_size,
            "accumulation_steps": config.accumulation_steps,
            "seed": config.seed,
        }

        # Pipeline stats (from self history)
        stats.update(
            {
                "epochs_trained": self.eval_history["epoch"][-1]
                if self.eval_history["epoch"]
                else 0,
                "best_test_fidelity": self.best_overall_fidelity,
                "final_train_fidelity": self.eval_history["fid_train"][-1]
                if self.eval_history["fid_train"]
                else None,
                "final_test_fidelity": self.eval_history["fid_test"][-1]
                if self.eval_history["fid_test"]
                else None,
                "num_eval_points": len(self.eval_history["epoch"]),
                "final_loss": self.loss_history["loss"][-1]
                if self.loss_history["loss"]
                else None,
                "final_lr": self.eval_history["lr"][-1]
                if self.eval_history["lr"]
                else None,
                "xtalk_fixes": sum(self.xtalk_history["n_ill"]),
                "xtalk_fix_events": len(self.xtalk_history["n_ill"]),
            }
        )

        # Optimizer state (from trainer.optimizer)
        if trainer.optimizer is not None:
            stats["optimizer"] = {
                "lr_per_group": [pg["lr"] for pg in trainer.optimizer.param_groups],
                "group_names": [
                    pg.get("name", "unnamed") for pg in trainer.optimizer.param_groups
                ],
            }

        if save_path is not None:
            import json

            path = pathlib.Path(save_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w") as f:
                json.dump(stats, f, indent=2, default=str)
            Log.info(f"Training stats exported to {path}")

        return stats


if __name__ == "__main__":
    from calippo.models import Bell, Clements
    from calippo.tools import get_device
    from calippo.dataloader import DataLoader

    # Use the GPU if CUDA is available, otherwise fall back to the CPU
    device = get_device()

    # Paths
    root_dir = pathlib.Path(__file__).resolve().parents[2]
    data_dir = root_dir / "data" / "synthetic_datasets"
    cal_dir = root_dir / "data" / "synthetic_calibrations"

    n_modes = 24
    arch = "bell"
    datapath = data_dir / f"{arch.upper()}{n_modes}" / "dataset.pkl"

    # Setup
    mesh_cls = Bell if arch == "bell" else Clements
    processor = mesh_cls(
        n_modes=n_modes,
        non_linear=True,
        unbalanced_beam_splitters=True,
        device=device,
        dtype=torch.float32,
    )
    cfg = TrainingConfig()

    # Data Loading - new unified DataLoader API
    loader = DataLoader.from_file(
        data_filepath=datapath,
        train_ratio=cfg.train_ratio,
        model=processor,
        device=device,
    )

    # Training
    trainer = Trainer(processor, cfg)
    pipeline = TrainingPipeline(trainer, cfg)
    try:
        # Use loader.train for minibatch iteration, get_full_* for evaluation
        pipeline.run(loader)
    except KeyboardInterrupt:
        Log.warn("Ctrl-C program interrupted.")

    # Export best model weights into data/synthetic_calibrations/
    val = f"{pipeline.best_overall_fidelity:.4f}".replace(".", "_")
    prefix = datapath.stem.replace("_random_data", "")  # e.g. "bell_6modes"
    cal_out_path = cal_dir / f"{prefix}_calibrated_F{val}.pkl"
    processor.export_calibration(cal_out_path, state_dict=pipeline.best_weights)
    Log.cal_export(str(cal_out_path))

    # Plot training results
    pipeline.plot_training_results(save_path="train_results.png")
    pipeline.export_stats(save_path="train_stats.json")

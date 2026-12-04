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

import copy
import math
import pathlib
import pickle
import time
from dataclasses import dataclass
from typing import Callable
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

    # Multi-Start Params
    train_ratio: float = 0.8
    current_2pi: float = 10.0
    target_fidelity: float = 0.9999
    num_starts: int = 10
    max_epochs: int = 1_000_000
    check_interval: int = 250

    # Stagnation & Escape Params
    escape_patience: int = 500
    max_escape_attempts: int = 15
    min_loss_rel_delta: float = 0.01
    xt_check_interval: int = 1001  # epochs counted from the start of each restart; 0 = off

    # Optimization
    initial_lr: float = 1e-7
    lr_scheduler_patience: int = 200
    lr_scheduler_factor: float = 0.5

    # Checkpointing
    checkpoint_interval: int = 1000
    checkpoint_dir: str = "checkpoints/"

    # Reproducibility
    seed: int = 42
    batch_size = 640


def linear_init_parameters(
    model,
    I_train,
    U_mag_train,
    current_2pi: float = 10.0,
    max_iter: int = 60,
    xt_reg: float = 1e-4,
    fid_weight: float = 0.5,
):
    """
    Precondition `static_phases` and `xtalk` on (I_train -> U_mag_train) with L-BFGS.
    Keeps the current parameters if the fidelity does not improve.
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
    # in-line updates
    with torch.no_grad():
        model.xtalk.abs_().mul_(model.xtalk_sign)
        if model.non_linear:  # for a linear model nl_factor is identically zero
            model.nl_factor.abs_()


def state_dict_to_cpu(model):
    """
    Detached CPU copy of the model state_dict. Keeping checkpoints on the CPU makes the saved pickle
    loadable on machines without CUDA, and does not hold GPU memory. `load_state_dict` copies the
    tensors back onto whatever device the model lives on.
    """
    sd = model.state_dict()
    return type(sd)((k, v.detach().cpu().clone()) for k, v in sd.items())


def _plot_lr_finder(lrs, losses, optimal_lr, optimal_loss, noise_idx):
    """Plot the LR range test curve with the optimal and noise-onset points marked."""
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
    max_lr: float = 1.0,
    steps: int = 100,
    plot_result: bool = True,
) -> float:
    """
    Classic LR range test: ramp the learning rate exponentially from
    `init_lr` to `max_lr` over `steps` optimizer steps, and pick the LR at
    the steepest point of descent *before* the loss starts climbing back up
    (which marks the onset of the noise-dominated regime).

    The model/optimizer state is restored to its pre-test values before
    returning, so this is a non-destructive probe.
    """
    initial_state = copy.deepcopy(model.state_dict())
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
        apply_constraints(model)

        lrs.append(param_group['lr'])
        losses.append(loss_val)
        param_group['lr'] *= mult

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
    """Reinitializes photonic processor static phases randomly in [0, 2π) and resets
    the cross-talk matrix to ideal diagonal coupling, applying structural masks.
    Sigma is set to π/4 everywhere.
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
    DIAG_TOLERANCE = 0.50  # max deviation of a diagonal entry from the reference diagonal
    OFFDIAG_LIMIT = 0.30  # max off-diagonal entry, as a fraction of the reference diagonal
    OFFDIAG_RESET = 0.10  # value an offending off-diagonal is reset to

    @staticmethod
    def analyze_anomalies(model):
        with torch.no_grad():
            used = model.xtalk_mask.bool()
            diag_used = used.diagonal()
            diag = model.xtalk.diagonal().abs()
            ref_diag = diag[diag_used].median().clamp_min(1e-8) if diag_used.any() else diag.new_tensor(1e-8)
            bad_diag = diag_used & ((diag - ref_diag).abs() > CrosstalkManager.DIAG_TOLERANCE * ref_diag)
            offdiag_used = used & ~torch.eye(used.shape[0], dtype=torch.bool, device=used.device)
            bad_off = offdiag_used & (model.xtalk.abs() > CrosstalkManager.OFFDIAG_LIMIT * ref_diag)
            return bad_diag, bad_off, ref_diag

    @staticmethod
    def reset_anomalies(model, bad_diag_mask, bad_offdiag_mask, ref_diag):
        with torch.no_grad():
            sign = model.xtalk_sign
            model.xtalk[bad_offdiag_mask] = sign[bad_offdiag_mask] * CrosstalkManager.OFFDIAG_RESET * ref_diag
            model.xtalk.diagonal()[bad_diag_mask] = sign.diagonal()[bad_diag_mask] * ref_diag

            sp_mask = bad_diag_mask & model.static_phases_mask.bool()
            n = sp_mask.sum().item()
            if n > 0:
                model.static_phases[sp_mask] = (
                    torch.rand(n, device=model.static_phases.device, dtype=model.static_phases.dtype) * 2 * torch.pi
                )


class Trainer:
    def __init__(self, model, config: TrainingConfig):
        self.model = model
        self.config = config
        self.criterion = torch.nn.MSELoss()
        self.optimizer = None
        self.scheduler = None

        self.init_optimizer(lr=1e-7)

    def init_optimizer(self, lr: float):
        params = list(self.model.parameters())
        try:
            # Fused Adam: one kernel for all parameters instead of several per parameter (CUDA only).
            fused = {"fused": True} if self.model.device.type == "cuda" else {}
            self.optimizer = torch.optim.Adam(params, lr=lr, **fused)
        except (RuntimeError, ValueError):
            self.optimizer = torch.optim.Adam(params, lr=lr)
        self.optimizer.state.clear()
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, factor=self.config.lr_scheduler_factor, patience=self.config.lr_scheduler_patience
        )

    def train_one_epoch(self, dataloader) -> float:
        if self.optimizer is None or self.scheduler is None:
            raise ValueError(
                "Set the optimizer and scheduler before proceeding with training:\n",
                f"Optimizer = {self.optimizer}, Scheduler = {self.scheduler}",
            )

        self.model.train()
        self.optimizer.zero_grad()

        i_train, u_train = next(dataloader)

        pred = self.model(i_train)
        loss = self.criterion(pred, u_train)

        loss.backward()
        self.optimizer.step()
        apply_constraints(self.model)

        loss_val = loss.item()
        self.scheduler.step(loss_val)
        return loss_val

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

    def run(self, train_data, test_data, resume_from: str | None = None):

        i_train, u_train = train_data
        i_test, u_test = test_data

        # Set seeds for reproducibility
        self._set_seeds(self.config.seed)

        # Resume from checkpoint if provided
        start_epoch = 0
        if resume_from:
            start_epoch = self._load_checkpoint(resume_from)
            print(f"Resumed from epoch {start_epoch}")

        linear_init_parameters(self.trainer.model, i_train, u_train)

        # Re-init and Find LR
        reinitialize_model_parameters(self.trainer.model, self.config.current_2pi) # TODO: improve here
        # opt_lr = lr_finder(
        #     model=self.trainer.model,
        #     optimizer=self.trainer.optimizer,
        #     criterion=self.trainer.criterion,
        #     i_train=i_train,
        #     u_target_train=u_train,
        #     plot=False,
        # )
        opt_lr = 1.48e-3
        self.trainer.init_optimizer(opt_lr)
        print(f"Best LR: {opt_lr:.3e}")

        batch_size = self.config.batch_size or len(i_train)
        train_loader = DataLoader(i_train, u_train, batch_size=batch_size, shuffle=True, device=i_train.device)

        best_loss = float('inf')
        epochs_no_improve = 0
        escape_attempts = 0
        nl_frozen = True
        sigma_frozen = True
        start_time = time.perf_counter()
        periodic_fix = True

        for epoch in range(self.config.max_epochs):

            loss = self.trainer.train_one_epoch(train_loader)

            # Stagnation tracking
            if loss < best_loss * (1.0 - self.config.min_loss_rel_delta):
                best_loss, epochs_no_improve = loss, 0
            else:
                epochs_no_improve += 1

            if epoch <= 1_000:
                xtci = self.config.xt_check_interval // 9
            else:
                xtci = self.config.xt_check_interval

            if self.config.xt_check_interval and epoch % xtci == 0 and periodic_fix:
                n_ill = self._repair_crosstalk()
                if n_ill > self.trainer.model.n_modes // 2 and xtci >= self.config.xt_check_interval:
                    print(f"XT FIX [periodic] - Found {n_ill} ill-elements in cross-talk matrix.")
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
                if self.trainer.model.non_linear and fid_test > 0.99 and nl_frozen:
                    print(" [ FID > 0.99 ] - Unfreezing phase shifters non-linear factors learning. ".center(120, '-'))
                    self.trainer.model.nl_factor.requires_grad = True
                    nl_frozen = False

                # Curriculum learning: unbalanced beam splitters
                if self.trainer.model.unbalanced_beam_splitters and fid_test > 0.98 and sigma_frozen:
                    print(" [ FID > 0.98 ] - Unfreezing splitting ratios learning. ".center(120, '-'))
                    self.trainer.model.sigma.requires_grad = True
                    sigma_frozen = False
                    periodic_fix = False

                # Save best weights globally
                if fid_test > self.best_overall_fidelity:
                    self.best_overall_fidelity = fid_test
                    self.best_weights = {k: v.clone() for k, v in self.trainer.model.state_dict().items()}

                # Checkpointing
                if epoch % self.config.checkpoint_interval == 0:
                    self._save_checkpoint(epoch)

            # Escape Logic
            if epochs_no_improve >= self.config.escape_patience:
                if escape_attempts >= self.config.max_escape_attempts:
                    print("Max escape attempts reached. Abandoning start.")
                    break

                # # Check cross-talk matrix
                # n_ill = self._repair_crosstalk(restart_lr=opt_lr)
                # if n_ill:
                #     escape_attempts += 1
                #     epochs_no_improve = 0
                #     print(
                #         f"XT FIX [{escape_attempts}/{self.config.max_escape_attempts}] -",
                #         f"Found {n_ill} ill-elements in cross-talk matrix.",
                #     )
                else:
                    print("Stagnation detected but no anomalies found.\n")
                    break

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
                ``run_multi_start()`` before plotting.
        """

        if not self.loss_history["epoch"]:
            raise ValueError("No training history found. Run run_multi_start() first.")

        ev, lh = self.eval_history, self.loss_history
        fig, (ax_fid, ax_loss) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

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
        ax_loss.set_xlabel("Global epoch")
        ax_loss.grid(True, alpha=0.3)

        ax_lr = ax_loss.twinx()
        ax_lr.semilogy(ev["epoch"], ev["lr"], color="tab:green", linestyle=":", label="Learning rate")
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


def load_data(
    data_filepath: str | pathlib.Path,
    train_ratio: float = 0.8,
    device: str | torch.device | None = None,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Load experimental data from disk.

    Parameters
    ----------
    data_filepath : str or pathlib.Path
        Path to the file containing the experimental data.
    train_ratio : float, default=0.8
        Fraction of the data to use for training.
    device : str or torch.device, optional
        Device on which parameters and buffers are stored. If None (default),
        CUDA is used when available, otherwise the CPU.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        A tuple containing the training and test data. Each subset is a triple of
        PyTorch tensors containing the currents, processed ``U_raw``, and processed
        ``U_measured``, respectively.
        Order: (i_train, u_exp_train) and (i_test, u_exp_test)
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

class DataLoader:
    """Infinite iterator over minibatches; each epoch consumes every sample."""
    def __init__(self, currents: torch.Tensor, targets: torch.Tensor,
                 batch_size: int, shuffle: bool = True,
                 device: torch.device | None = None):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if len(currents) != len(targets):
            raise ValueError("currents and targets must have the same length")
        if len(currents) == 0:
            raise ValueError("dataset must not be empty")

        self.currents = currents
        self.targets = targets
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.device = device or currents.device
        self.n_samples = len(currents)
        self.position = 0
        self._start_epoch()

    def _start_epoch(self):
        if self.shuffle:
            self.indices = torch.randperm(self.n_samples, device=self.device)
        else:
            self.indices = torch.arange(self.n_samples, device=self.device)
        self.position = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.position >= self.n_samples:
            self._start_epoch()

        end = min(self.position + self.batch_size, self.n_samples)
        idx = self.indices[self.position:end]
        self.position = end
        return self.currents[idx], self.targets[idx]

    def __len__(self):
        return (self.n_samples + self.batch_size - 1) // self.batch_size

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
    # data_dir = root_dir / "data" / "clements_6modes_chromium_vienna"
    data_dir = root_dir / "data" / "synthetic_datasets"
    cal_dir = root_dir / "data" / "synthetic_calibrations"

    n_modes = 12
    arch = "bell"
    datapath = data_dir / f"{arch}_{n_modes}modes_random_data.pkl"
    # datapath = data_dir / "20261117_PIC6810.pkl"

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

    # Data Loading
    train_bundle, test_bundle = load_data(
        data_filepath=datapath,
        train_ratio=cfg.train_ratio,
        device=device,
    )

    # Training
    trainer = Trainer(processor, cfg)
    pipeline = TrainingPipeline(trainer, cfg)
    try:
        pipeline.run(train_bundle, test_bundle)
    except KeyboardInterrupt:
        print("Ctrl-C program interrupted.\n")

    # Export best model weights into data/synthetic_calibrations/
    val = f"{pipeline.best_overall_fidelity:.4f}".replace(".", "_")
    prefix = datapath.stem.replace("_random_data", "")  # e.g. "bell_6modes"
    cal_out_path = cal_dir / f"{prefix}_calibrated_F{val}.pkl"
    processor.export_calibration(cal_out_path, state_dict=pipeline.best_weights)

    # Plot training results
    pipeline.plot_training_results(save_path="train_results.png")

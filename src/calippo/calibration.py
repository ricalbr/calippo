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

import json
import math
import pathlib
import pickle
import sys
import time
import types
from dataclasses import asdict, dataclass

import matplotlib.figure
import matplotlib.pyplot as plt
import torch

from calippo.dataloader import DataLoader
from calippo.models.base import Mesh
from calippo.tools import amplitude_fidelity, save_pickle
from calippo.train_logger import Log, TrainMetrics


@dataclass
class TrainingConfig:
    """All the settings of a calibration. The defaults work for every number of modes."""

    # Run
    target_fidelity: float = 0.99999
    max_epochs: int = 500_000
    check_interval: int = 25  # epochs between two evaluations
    seed: int = 42
    train_ratio: float = 0.8
    current_2pi: float = 10.0  # mA for a 2pi phase shift, first guess
    accumulation_steps: int = (
        1  # minibatches per epoch. 1: chosen from the number of modes
    )
    cpu_chunk_size: int = 2**17  # complex numbers per layer, see Trainer._n_chunks

    # Learning rate, in rad per step (see Trainer.init_optimizer)
    initial_lr: float = 0.1
    min_lr: float = 1e-6

    # Start: cross-talk described by two numbers, new random phases when it gets stuck
    structured_batch: int = 256
    escape_patience: int = (
        100  # epochs without progress before a restart at N=16, grows as N^2 (see run)
    )
    # Above it a start is good: free the cross-talk, not restart. Lower above N=20. None: 0.95, or 0.90 for a redundant
    # chip, because the measured ones stop at 0.92 to 0.93 with two cross-talk numbers
    restart_fidelity: float | None = None
    max_restarts: int = 30
    stuck_lr_reductions: int = 3  # restart also when still below curriculum_xtalk_fidelity after this many reductions

    # Afterwards: repair the cross-talk or lower the learning rate when it gets stuck
    finetune_patience: int = 25  # epochs without progress
    min_loss_rel_delta: float = (
        0.01  # smallest relative decrease of the loss that counts as progress
    )
    escape_lr_reduction: float = 0.5
    max_escape_attempts: int = 20

    # Test fidelity that frees each group of parameters
    curriculum_xtalk_fidelity: float = 0.99
    curriculum_sigma_fidelity: float = 0.98
    curriculum_nl_fidelity: float = 0.99

    # Stop when the test fidelity drops and the train fidelity rises for this many evaluations in a row
    overfit_patience: int = 5
    overfit_tol: float = 1e-6

    # Checkpoints
    checkpoint_dir: str = "checkpoints/"
    checkpoint_interval: int = 300
    min_checkpoint_epoch: int = 200
    min_checkpoint_fidelity: float = 0.95
    checkpoint_keep_last: int = 5


def __getattr__(name: str):
    """Checkpoints saved before 2026-12-27 contain config classes that no longer exist: read them as plain namespaces."""
    if name == "TrainingHyperparams" or name.endswith("Config"):
        return types.SimpleNamespace
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def read_checkpoint(path: str | pathlib.Path) -> dict:
    """Checkpoints of December 2026 look for their config class in ``calibration`` or ``__main__``, because this file was
    run from its own folder. While they are read, both names mean this module."""
    names = ("calibration", "__main__")
    before = {name: sys.modules.get(name) for name in names}
    sys.modules.update(dict.fromkeys(names, sys.modules[__name__]))
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    finally:
        for name, module in before.items():
            if module is None:
                del sys.modules[name]
            else:
                sys.modules[name] = module


def apply_constraints(model: Mesh) -> None:
    """Give the parameters their known signs, in place: those that the layout fixes to the cross-talk, and the positive one
    to the non-linear factors, because a heater gets more resistive when it is hot."""
    with torch.no_grad():
        flat, free = model.xtalk.view(-1), model.xtalk_sign_free
        kept = flat[free]
        model.xtalk.abs_().mul_(model.xtalk_sign)
        flat[free] = kept
        model.nl_factor.abs_()


def state_dict_to_cpu(model: Mesh) -> dict[str, torch.Tensor]:
    """Copy of the model weights on the CPU: no GPU memory used, and readable on machines without CUDA."""
    return {
        name: value.detach().cpu().clone() for name, value in model.state_dict().items()
    }


def reinitialize_model_parameters(model: Mesh, current_2pi: float) -> None:
    """Random static phases in [0, 2pi), diagonal cross-talk with 2pi at ``current_2pi``, balanced beam splitters and
    linear heaters. Beam splitters and non-linear factors are frozen."""
    with torch.no_grad():
        random_phases = torch.rand_like(model.static_phases) * 2 * torch.pi
        model.static_phases.copy_(random_phases * model.static_phases_mask)
        model.xtalk.zero_().fill_diagonal_(1.0).mul_(
            2 * torch.pi / current_2pi**2
        ).mul_(model.xtalk_mask)
        model.sigma.fill_(torch.pi / 4)
        model.nl_factor.zero_()
    if model.unbalanced_beam_splitters:
        model.sigma.requires_grad = False
    if model.non_linear:
        model.nl_factor.requires_grad = False


def heat_profile_xtalk(model: Mesh) -> torch.Tensor:
    """Cross-talk matrix of the heat profile closest to the one of the model (least squares on its amplitude and decay)."""

    def profile(decay: float) -> torch.Tensor:
        shape = {"dtype": model.dtype, "device": model.device, "redundant": model.redundant}
        return model.compute_crosstalk_matrix(model.n_modes, 1.0, decay, **shape) * model.xtalk_mask

    # The heat is amplitude * (own waveguide + decay * other waveguides): linear in amplitude and amplitude * decay
    own = profile(0.0)
    others = profile(1.0) - own
    parts = torch.stack([own.flatten(), others.flatten()])
    weights = torch.linalg.solve(parts @ parts.T, parts @ model.xtalk.detach().flatten())
    return weights[0] * own + weights[1] * others


def repair_crosstalk(model: Mesh) -> int:
    """Reset implausible cross-talk coefficients, and return how many they are.

    The reference is the median of the diagonal. A diagonal entry is implausible when it is more than 50% away from it,
    and its heater also gets a new random static phase. The others are implausible above 30%, and are reset to 10%.

    In a redundant chip some heaters are on the lower arm of the others, and their coefficients are as large as the
    diagonal. There the others are implausible when they are more than 30% away from the heat profile, and go back to it.
    """
    with torch.no_grad():
        xtalk, sign, used = model.xtalk, model.xtalk_sign, model.static_phases_mask
        diag = xtalk.diagonal().abs()
        reference = diag[used].median().clamp_min(1e-8)
        bad_diag = used & ((diag - reference).abs() > 0.5 * reference)
        expected = heat_profile_xtalk(model) if model.redundant else torch.zeros_like(xtalk)
        bad_off = model.xtalk_mask & ((xtalk - expected).abs() > 0.3 * reference)
        bad_off.fill_diagonal_(False)

        xtalk[bad_off] = (expected if model.redundant else sign * 0.1 * reference)[bad_off]
        n_diag, n_off = int(bad_diag.sum()), int(bad_off.sum())
        if n_diag:
            xtalk.diagonal()[bad_diag] = sign.diagonal()[bad_diag] * reference
            new_phases = (
                torch.rand(n_diag, device=xtalk.device, dtype=xtalk.dtype)
                * 2
                * torch.pi
            )
            model.static_phases[bad_diag] = new_phases
        return n_diag + n_off


class Trainer:
    def __init__(self, model: Mesh, config: TrainingConfig):
        self.model = model
        self.config = config
        # (log amplitude, logit decay) of the thermal profile while the cross-talk is structured, None once it is free
        self.structure: torch.nn.Parameter | None = None
        self.set_current_statistics(
            torch.full((1, model.n_phases), config.current_2pi / math.sqrt(2))
        )
        self.init_optimizer(config.initial_lr)

    @property
    def lr(self) -> float:
        """Base learning rate, in rad."""
        return self.optimizer.param_groups[0]["lr"]

    def set_current_statistics(self, currents: torch.Tensor) -> None:
        """Mean of I^2 per heater and its overall scale: the change of variables used by ``_step``."""
        I2 = currents.to(self.model.device, self.model.dtype) ** 2
        self.center = I2.mean(0)
        self.scale = self.center.mean().item() / math.sqrt(
            3
        )  # std of I^2 uniform in [0, 2 * mean]

    def init_optimizer(self, lr: float) -> None:
        """New Adam with base learning rate ``lr`` in rad. The multipliers convert it to the units of each parameter, so
        that all of them move the phases by comparable amounts and the same value works for every number of modes."""
        ampl = 2 * math.pi / self.config.current_2pi**2
        lr_mult = {
            "static_phases": 1.0,
            "xtalk": 1 / (3 * self.scale),
            "nl_factor": 1 / (3 * ampl * (2 * self.center.mean().item()) ** 2),
            "sigma": 0.1,
        }
        params = dict(self.model.named_parameters())
        if (
            self.structure is not None
        ):  # the matrix still gets a gradient, but only its two parameters are updated
            params["xtalk"] = self.structure
            lr_mult["xtalk"] = 1 / 3
        groups = [
            {"params": [param], "lr": lr * lr_mult[name], "name": name}
            for name, param in params.items()
            if param.requires_grad
        ]
        self.optimizer = torch.optim.Adam(
            groups, fused=True if self.model.device.type == "cuda" else None
        )

    def start_structured(self) -> None:
        """Describe the whole cross-talk matrix with two numbers, starting from 2pi at ``current_2pi`` and weak decay.

        From random phases the full matrix has too many unknowns: large meshes never leave the random level.
        """
        self.structure = torch.nn.Parameter(
            torch.tensor([0.0, -3.0], device=self.model.device, dtype=self.model.dtype)
        )
        with torch.no_grad():
            self.model.xtalk.copy_(self._structured_xtalk())

    def _structured_xtalk(self) -> torch.Tensor:
        model = self.model
        ampl = 2 * torch.pi / self.config.current_2pi**2 * self.structure[0].exp()
        xtalk = model.compute_crosstalk_matrix(
            model.n_modes,
            ampl,
            self.structure[1].sigmoid(),
            dtype=model.dtype,
            device=model.device,
            redundant=model.redundant,
        )
        return xtalk * model.xtalk_mask

    def _step(self) -> None:
        """Optimizer step in decoupled variables.

        I^2 has a large mean, so a change of the cross-talk also shifts the average phases and Adam, which treats every
        parameter on its own, crawls. The step is taken on ``static_phases + xtalk @ mean(I^2)`` and ``xtalk`` instead:
        the gradient is converted before the step, the static phases after it. The physical model does not change.
        """
        static, xtalk = self.model.static_phases, self.model.xtalk
        with torch.no_grad():
            xtalk.grad.addr_(static.grad, self.center, alpha=-1)
            previous = xtalk.clone()
        if self.structure is not None:
            self._structured_xtalk().backward(xtalk.grad)
        self.optimizer.step()
        with torch.no_grad():
            if self.structure is not None:
                xtalk.copy_(self._structured_xtalk())
            apply_constraints(self.model)
            static.sub_(previous.neg_().add_(xtalk) @ self.center)

    def _n_chunks(self, batch: torch.Tensor) -> int:
        """Pieces to split a batch into so that the light of one layer, (B, N, N), fits in the CPU cache."""
        if batch.device.type != "cpu":
            return 1
        return max(
            1, round(len(batch) * self.model.n_modes**2 / self.config.cpu_chunk_size)
        )

    def train_one_epoch(self, dataloader) -> float:
        """One optimizer step on ``accumulation_steps`` minibatches. Returns their mean loss."""
        self.model.train()
        self.model.zero_grad()
        self.optimizer.zero_grad()
        # Structured cross-talk has few unknowns: a small batch is enough, and many times faster
        structured = self.structure is not None
        accum_steps = 1 if structured else self.config.accumulation_steps
        total_loss = 0.0
        for _ in range(accum_steps):
            currents, target = next(dataloader)
            if structured:
                currents, target = (
                    currents[: self.config.structured_batch],
                    target[: self.config.structured_batch],
                )
            n = self._n_chunks(currents)
            for i_chunk, u_chunk in zip(
                currents.chunk(n), target.chunk(n)
            ):  # same gradient as the whole batch
                weight = len(i_chunk) / len(currents) / accum_steps
                loss = (
                    torch.nn.functional.mse_loss(self.model(i_chunk), u_chunk) * weight
                )
                loss.backward()
                total_loss += loss.item()
        self._step()
        return total_loss

    @torch.no_grad()
    def evaluate(self, currents: torch.Tensor, target: torch.Tensor) -> float:
        """Mean amplitude fidelity."""
        self.model.eval()
        prediction = torch.cat(
            [
                self.model(i_chunk)
                for i_chunk in currents.chunk(self._n_chunks(currents))
            ]
        )
        return amplitude_fidelity(target, prediction).mean().item()


class TrainingPipeline:
    """Full calibration: start, curriculum, repairs, learning rate, checkpoints. ``best_weights`` is the result."""

    def __init__(self, trainer: Trainer, config: TrainingConfig):
        self.trainer = trainer
        self.config = config
        self.best_overall_fidelity = -1.0
        self.best_weights: dict[str, torch.Tensor] | None = None
        self.n_starts = self.n_repairs = 0  # random starts made, and cross-talk coefficients reset
        self.loss_history: dict[str, list] = {"epoch": [], "loss": []}
        self.eval_history: dict[str, list] = {
            "epoch": [],
            "fid_train": [],
            "fid_test": [],
            "lr": [],
        }

    def run(
        self, loader: DataLoader, resume_from: str | None = None
    ) -> tuple[bool, int, float]:
        """Calibrate, from random phases or from the checkpoint ``resume_from``. The epochs go on from those of the
        checkpoint, and ``max_epochs`` is the total.

        Returns whether the target was reached, the last epoch and the test fidelity.
        """
        trainer, model, config = self.trainer, self.trainer.model, self.config
        i_train, u_train = loader.get_full_train()
        i_test, u_test = loader.get_full_test()
        trainer.set_current_statistics(i_train)
        i_train, u_train = (
            i_train[: len(i_test)],
            u_train[: len(i_test)],
        )  # enough to measure the train fidelity
        batches = loader.train

        self._set_seeds(config.seed)
        if config.accumulation_steps == 1:
            config.accumulation_steps = (
                4 if model.n_modes > 24 else 2 if model.n_modes > 16 else 1
            )
        if config.restart_fidelity is None:
            config.restart_fidelity = 0.90 if model.redundant else 0.95
        first_epoch = 0
        if resume_from:
            first_epoch = self._load_checkpoint(resume_from) + 1
            Log.resume(first_epoch - 1, 1)
        else:
            self._start()
        restart_lr = trainer.lr
        Log.info(f"Batch size    : {loader.batch_size} x {config.accumulation_steps}")
        Log.begin_training()

        # Measured from N=6 to 32: a small mesh soon shows if a start is good, a large one stays longer at the random
        # level. The fidelity that two cross-talk numbers can reach goes down in proportion to N
        start_patience = max(
            config.finetune_patience, config.escape_patience * (model.n_modes / 16) ** 2
        )
        good_fidelity = 1 - (1 - config.restart_fidelity) * max(1, model.n_modes / 20)

        best_loss, stuck, restarts, attempts = math.inf, 0, 0, 0
        epoch, fid_test, start_time = first_epoch - 1, -1.0, time.perf_counter()
        for epoch in range(first_epoch, config.max_epochs):
            loss = trainer.train_one_epoch(batches)
            if loss < best_loss * (1 - config.min_loss_rel_delta):
                best_loss, stuck = loss, 0
            else:
                stuck += 1

            if epoch and epoch % config.check_interval == 0:
                few = slice(
                    1000 if trainer.structure is not None else None
                )  # a rough value is enough for the start
                fid_train, fid_test = (
                    trainer.evaluate(i_train[few], u_train[few]),
                    trainer.evaluate(i_test[few], u_test[few]),
                )
                now = time.perf_counter()
                self._record(
                    epoch,
                    loss,
                    fid_train,
                    fid_test,
                    (now - start_time) * 1000 / config.check_interval,
                )
                start_time = now
                if fid_test >= self.best_overall_fidelity:
                    self.best_overall_fidelity, self.best_weights = (
                        fid_test,
                        state_dict_to_cpu(model),
                    )
                if fid_test >= config.target_fidelity:
                    Log.target_reached(config.target_fidelity, epoch, fid_test)
                    self._save_checkpoint(epoch, is_best=True)
                    return True, epoch, fid_test
                self._unfreeze(fid_test)
                late_enough = (
                    epoch % config.checkpoint_interval == 0
                    and epoch >= config.min_checkpoint_epoch
                )
                if late_enough and fid_test >= config.min_checkpoint_fidelity:
                    self._save_checkpoint(epoch)
                # During the start the fidelity goes up and down, and a bad start ends with a restart
                if trainer.structure is None and self._is_overfitting():
                    Log.warn(
                        "Overfitting: the test fidelity drops while the train fidelity rises."
                    )
                    break

            good_start = (
                fid_test > good_fidelity
            )  # as good as the structured cross-talk gets
            starting = trainer.structure is not None
            if stuck < (
                start_patience
                if starting and not good_start
                else config.finetune_patience
            ):
                continue
            stuck = 0
            exhausted = attempts >= config.max_escape_attempts
            can_restart = (
                fid_test < config.curriculum_xtalk_fidelity
                and restarts < config.max_restarts
            )
            if starting and not good_start and restarts < config.max_restarts:
                Log.info(
                    "No progress with structured cross-talk, restarting from new random phases"
                )
                self._start()
                best_loss = (
                    math.inf
                )  # a new start must not compete with the end of the one before
                restarts += 1
            elif starting:
                if (
                    not good_start and self.best_weights is not None
                ):  # continue from the best start
                    model.load_state_dict(self.best_weights)
                self._unfreeze(fid_test, crosstalk=True)
            elif exhausted and not can_restart:
                Log.max_escapes()
                break
            elif not exhausted and (n_ill := repair_crosstalk(model)):
                attempts += 1
                self.n_repairs += n_ill
                Log.xt_fix(f"escape {attempts}/{config.max_escape_attempts}", n_ill)
                trainer.init_optimizer(restart_lr)
            elif (
                can_restart
                and (
                    exhausted
                    or trainer.lr
                    <= restart_lr
                    * config.escape_lr_reduction**config.stuck_lr_reductions
                )
            ):  # a few static phases are wrong by pi: the others compensate, or the repairs never end
                Log.info(f"Stuck at {fid_test:.5f}, restarting from new random phases")
                self._start()
                restart_lr, best_loss, attempts = trainer.lr, math.inf, 0
                restarts += 1
            elif trainer.lr * config.escape_lr_reduction < config.min_lr:
                Log.info("Stopping: no progress at the smallest learning rate")
                break
            else:
                attempts += 1
                for group in trainer.optimizer.param_groups:
                    group["lr"] *= config.escape_lr_reduction
                Log.info(f"LR reduced to {trainer.lr:.2e} (no anomalies, fine-tuning)")

        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)
        return False, epoch, trainer.evaluate(i_test, u_test)

    def _set_seeds(self, seed: int) -> None:
        """Synthetic data is generated with ``torch.manual_seed(seed)`` and draws its static phases first, as the
        training does. Another stream keeps the start random when both use the same seed."""
        torch.manual_seed(seed + 1_000_003)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)

    def _start(self) -> None:
        """New random phases, with the two-parameter cross-talk."""
        self.n_starts += 1
        reinitialize_model_parameters(self.trainer.model, self.config.current_2pi)
        self.trainer.start_structured()
        self.trainer.init_optimizer(self.config.initial_lr)

    def _unfreeze(self, fid_test: float, crosstalk: bool = False) -> None:
        """Curriculum: train more parameters once the fidelity is high enough, with a new Adam at the same learning rate.
        ``crosstalk`` frees the cross-talk matrix at any fidelity."""
        trainer, model, config = self.trainer, self.trainer.model, self.config
        freed = []
        if trainer.structure is not None and (
            crosstalk or fid_test > config.curriculum_xtalk_fidelity
        ):
            trainer.structure = None
            freed.append("cross-talk matrix")
        for name, param, exists, threshold in (
            (
                "non-linear factors",
                model.nl_factor,
                model.non_linear,
                config.curriculum_nl_fidelity,
            ),
            (
                "splitting ratios",
                model.sigma,
                model.unbalanced_beam_splitters,
                config.curriculum_sigma_fidelity,
            ),
        ):
            if exists and not param.requires_grad and fid_test > threshold:
                param.requires_grad = True
                freed.append(name)
        if freed:
            Log.curriculum(", ".join(freed), fid_test)
            trainer.init_optimizer(trainer.lr)

    def _is_overfitting(self) -> bool:
        """Test fidelity down and train fidelity up in each of the last ``overfit_patience`` evaluations."""
        n, tol = self.config.overfit_patience, self.config.overfit_tol
        test, train = (
            self.eval_history["fid_test"][-n - 1 :],
            self.eval_history["fid_train"][-n - 1 :],
        )
        pairs = zip(test, test[1:], train, train[1:])
        return len(test) == n + 1 and all(
            t1 < t0 - tol and f1 > f0 + tol for t0, t1, f0, f1 in pairs
        )

    def _record(
        self,
        epoch: int,
        loss: float,
        fid_train: float,
        fid_test: float,
        ms_per_epoch: float,
    ) -> None:
        """Print one evaluation and add it to the histories."""
        Log.epoch(TrainMetrics(epoch, 0, fid_train, fid_test, loss, ms_per_epoch))
        for key, value in (
            ("epoch", epoch),
            ("fid_train", fid_train),
            ("fid_test", fid_test),
            ("lr", self.trainer.lr),
        ):
            self.eval_history[key].append(value)
        self.loss_history["epoch"].append(epoch)
        self.loss_history["loss"].append(loss)

    def _save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        """Save everything needed to resume, on the CPU, and delete the oldest periodic checkpoints."""
        model, structure = self.trainer.model, self.trainer.structure
        checkpoint = {
            "epoch": epoch,
            "model_state": state_dict_to_cpu(model),
            "param_requires_grad": {
                name: param.requires_grad for name, param in model.named_parameters()
            },
            "structure": None if structure is None else structure.detach().cpu(),
            "optimizer_state": self.trainer.optimizer.state_dict(),
            "best_fidelity": self.best_overall_fidelity,
            "best_weights": self.best_weights,
            "n_starts": self.n_starts,
            "n_repairs": self.n_repairs,
            "loss_history": self.loss_history,
            "eval_history": self.eval_history,
            "config": asdict(self.config),
        }
        folder = pathlib.Path(self.config.checkpoint_dir)
        prefix = f"checkpoint_{model.architecture.lower()}{model.n_modes}modes"
        path = folder / (
            f"{prefix}_best.pkl" if is_best else f"{prefix}_epoch_{epoch}.pkl"
        )
        save_pickle(path, checkpoint)
        Log.checkpoint(str(path))

        if not is_best and self.config.checkpoint_keep_last > 0:
            periodic = sorted(
                folder.glob(f"{prefix}_epoch_*.pkl"), key=lambda p: p.stat().st_mtime
            )
            for old in periodic[: -self.config.checkpoint_keep_last]:
                old.unlink(missing_ok=True)

    def _load_checkpoint(self, path: str | pathlib.Path) -> int:
        """Restore a checkpoint and return its epoch."""
        checkpoint = read_checkpoint(path)
        trainer, model = self.trainer, self.trainer.model
        model.load_state_dict(checkpoint["model_state"])
        for name, param in model.named_parameters():
            param.requires_grad = checkpoint.get("param_requires_grad", {}).get(
                name, param.requires_grad
            )

        structure = checkpoint.get("structure")
        trainer.structure = (
            None
            if structure is None
            else torch.nn.Parameter(structure.to(model.device))
        )
        if "structure" in checkpoint:
            trainer.init_optimizer(self.config.initial_lr)
            trainer.optimizer.load_state_dict(checkpoint["optimizer_state"])
        else:  # saved before 2026-12-27: its optimizer state and learning rates are in other units
            trainer.init_optimizer(self.config.initial_lr / 10)

        self.best_overall_fidelity = checkpoint["best_fidelity"]
        self.best_weights = checkpoint["best_weights"]
        self.n_starts, self.n_repairs = checkpoint.get("n_starts", 1), checkpoint.get("n_repairs", 0)
        self.loss_history = checkpoint["loss_history"]
        self.eval_history = checkpoint["eval_history"]
        return checkpoint["epoch"]

    def plot_training_results(
        self, save_path: str | None = None, show: bool = False
    ) -> matplotlib.figure.Figure:
        """Plot fidelities (top) and loss with learning rate (bottom) against the epoch."""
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

    def export_stats(self, save_path: str | pathlib.Path | None = None) -> dict:
        """Model, configuration and results of the training in one dictionary, also saved as JSON in ``save_path``."""
        if not self.eval_history["epoch"]:
            raise ValueError("No training history found. Run training first.")
        model, history = self.trainer.model, self.eval_history
        stats = {
            "architecture": model.architecture,
            "n_modes": model.n_modes,
            "n_phases": model.n_phases,
            "n_used_phases": model.n_used_phases,
            "redundant": model.redundant,
            "non_linear": model.non_linear,
            "unbalanced_beam_splitters": model.unbalanced_beam_splitters,
            "device": str(model.device),
            "dtype": str(model.dtype).replace("torch.", ""),
            "total_trainable_params": model.training_parameters,
            "xtalk_nonzero_elements": int(model.xtalk_mask.sum()),
            **asdict(self.config),
            "epochs_trained": history["epoch"][-1],
            "random_starts": self.n_starts,
            "repaired_crosstalk": self.n_repairs,
            "best_test_fidelity": self.best_overall_fidelity,
            "final_train_fidelity": history["fid_train"][-1],
            "final_test_fidelity": history["fid_test"][-1],
            "num_eval_points": len(history["epoch"]),
            "final_loss": self.loss_history["loss"][-1],
            "final_lr": history["lr"][-1],
        }
        if save_path is not None:
            path = pathlib.Path(save_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(stats, indent=2, default=str))
            Log.info(f"Training stats exported to {path}")
        return stats


if __name__ == "__main__":
    from calippo.models import Bell, Clements
    from calippo.tools import get_device

    # Use the GPU if CUDA is available, otherwise fall back to the CPU
    device = get_device()

    # Paths
    root_dir = pathlib.Path(__file__).resolve().parents[2]
    data_dir = root_dir / "data" / "synthetic_datasets"
    cal_dir = root_dir / "data" / "synthetic_calibrations"

    n_modes = 6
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
        n_params=processor.training_parameters,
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

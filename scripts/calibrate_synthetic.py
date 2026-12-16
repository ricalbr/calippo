"""
Generate synthetic dataset and run calibration pipeline.

This module combines synthetic data generation (via simulation.py) with
the training pipeline (via calibration.py) in a single workflow.
Outputs are saved to a local 'outputs/' directory in the current working directory.
"""

from __future__ import annotations

import json
import pathlib
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch

from calippo.simulation import generate_synthetic_dataset
from calippo.calibration import TrainingConfig, TrainingHyperparams, CheckpointConfig, ReproConfig, Trainer, TrainingPipeline
from calippo.dataloader import DataLoader
from calippo.models import Bell, Clements
from calippo.tools import get_device


@dataclass
class CalibrationReport:
    """Structured report for a calibration run."""
    # Configuration
    n_modes: int
    architecture: str
    max_epochs: int
    check_interval: int
    checkpoint_interval: int
    target_fidelity: float
    num_samples: int | None
    samples_per_param: float
    xtalk_ampl: float
    decay: float
    noise: float
    dtype: str
    seed: int

    # Model parameters
    n_phases: int
    n_used_phases: int
    training_parameters: int
    non_linear: bool
    unbalanced_beam_splitters: bool

    # Results
    final_fidelity: float
    best_fidelity: float
    epochs_trained: int
    target_reached: bool
    training_time_sec: float

    # File paths
    calibration_path: str
    dataset_path: str
    calibrated_path: str
    plot_path: str
    report_path: str

    # Training history (summarized)
    final_train_fidelity: float | None = None
    final_lr: float | None = None
    n_escape_attempts: int = 0
    n_xtalk_fixes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | pathlib.Path) -> None:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"Calibration report saved to: {path}")


def generate_and_calibrate(
    n_modes: int = 6,
    arch: str = "bell",
    max_epochs: int = 5000,
    check_interval: int = 25,
    checkpoint_interval: int = 100,
    target_fidelity: float = 0.9999,
    num_samples: int | None = None,
    samples_per_param: float = 1.25,
    xtalk_ampl: float = 0.06,
    decay: float = 0.2,
    noise: float = 0.05,
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
    output_dir: str | pathlib.Path | None = None,
    verbose: bool = True,
) -> dict:
    # Setup output directory
    if output_dir is None:
        output_dir = pathlib.Path.cwd() / "outputs"
    else:
        output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create subdirectories
    cal_dir = output_dir / "synthetic_calibrations" / f"{arch.upper()}{n_modes}"
    data_dir = output_dir / "synthetic_datasets" / f"{arch.upper()}{n_modes}"
    cal_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'='*60}")
    print(f"Generating synthetic data for N={n_modes} modes ({arch.upper()})")
    print(f"{'='*60}")

    # Step 1: Generate synthetic calibration and dataset
    cal_path, dataset_path = generate_synthetic_dataset(
        n_modes=n_modes,
        num_samples=num_samples,
        samples_per_param=samples_per_param,
        xtalk_ampl=xtalk_ampl,
        decay_factor=decay,
        noise=noise,
        dtype=dtype,
        arch=arch,
        seed=seed,
    )

    # Step 2: Load dataset using DataLoader - get device ONCE and use it everywhere
    print(f"\nLoading dataset from: {dataset_path}")
    device = get_device()
    mesh_cls = Bell if arch.lower() == "bell" else Clements
    processor = mesh_cls(
        n_modes=n_modes,
        non_linear=True,
        unbalanced_beam_splitters=True,
        device=device,
        dtype=dtype,
        verbose=verbose,
    )

    cfg = TrainingConfig(
        hyperparams=TrainingHyperparams(
            target_fidelity=target_fidelity,
            max_epochs=max_epochs,
            check_interval=check_interval,
        ),
        checkpoint=CheckpointConfig(
            checkpoint_interval=checkpoint_interval,
            checkpoint_dir=str(cal_dir),
            min_checkpoint_epoch=0,
            min_checkpoint_fidelity=0.0,
        ),
        repro=ReproConfig(seed=seed),
    )

    loader = DataLoader.from_file(
        data_filepath=dataset_path,
        train_ratio=cfg.train_ratio,
        n_params=processor.training_parameters,
        device=device,
    )

    # Step 3: Run calibration pipeline
    print(f"\nStarting calibration pipeline for N={n_modes}...")
    print(f"Config: max_epochs={max_epochs}, check_interval={check_interval}, "
          f"checkpoint_interval={checkpoint_interval}")

    trainer = Trainer(processor, cfg)
    pipeline = TrainingPipeline(trainer, cfg)

    start_time = time.perf_counter()
    try:
        target_reached, final_epoch, final_fid = pipeline.run(loader)
    except KeyboardInterrupt:
        print("\nCalibration interrupted by user.")
        target_reached = False
        final_epoch = -1
        final_fid = pipeline.best_overall_fidelity
    training_time = time.perf_counter() - start_time

    # Step 4: Export calibrated model
    val = f"{pipeline.best_overall_fidelity:.4f}".replace(".", "_")
    prefix = f"{arch.lower()}_{n_modes}modes"
    calibrated_path = cal_dir / f"{prefix}_calibrated_F{val}.pkl"
    processor.export_calibration(calibrated_path, state_dict=pipeline.best_weights)
    print(f"\nCalibrated model exported to: {calibrated_path}")

    # Step 5: Save training plot
    plot_path = output_dir / f"{prefix}_training_plot.png"
    pipeline.plot_training_results(save_path=str(plot_path))
    print(f"Training plot saved to: {plot_path}")

    # Create structured report
    report = CalibrationReport(
        n_modes=n_modes,
        architecture=arch,
        max_epochs=max_epochs,
        check_interval=check_interval,
        checkpoint_interval=checkpoint_interval,
        target_fidelity=target_fidelity,
        num_samples=num_samples,
        samples_per_param=samples_per_param,
        xtalk_ampl=xtalk_ampl,
        decay=decay,
        noise=noise,
        dtype=str(dtype),
        seed=seed,
        n_phases=processor.n_phases,
        n_used_phases=processor.n_used_phases,
        training_parameters=processor.training_parameters,
        non_linear=processor.non_linear,
        unbalanced_beam_splitters=processor.unbalanced_beam_splitters,
        final_fidelity=final_fid,
        best_fidelity=pipeline.best_overall_fidelity,
        epochs_trained=final_epoch,
        target_reached=target_reached,
        training_time_sec=training_time,
        calibration_path=str(cal_path),
        dataset_path=str(dataset_path),
        calibrated_path=str(calibrated_path),
        plot_path=str(plot_path),
        report_path="",  # Will be set after saving
        final_train_fidelity=pipeline._last_fid_train if hasattr(pipeline, '_last_fid_train') else None,
        final_lr=pipeline.trainer.optimizer.param_groups[0]['lr'] if pipeline.trainer.optimizer else None,
        n_escape_attempts=len(pipeline.xtalk_history.get("epoch", [])),
        n_xtalk_fixes=sum(pipeline.xtalk_history.get("n_ill", [])),
    )

    # Save report
    report_path = cal_dir / f"{prefix}_report.json"
    report.report_path = str(report_path)
    report.save(report_path)

    return report.to_dict()


def run_multiple_modes(
    mode_list: list[int] = [6, 12, 24],
    arch: str = "bell",
    max_epochs: int = 5000,
    check_interval: int = 25,
    checkpoint_interval: int = 100,
    target_fidelity: float = 0.99999,
    verbose: bool = True,
    **kwargs,
) -> dict[int, dict]:
    results = {}
    for n_modes in mode_list:
        print(f" Processing N={n_modes} modes ".upper().center(60, '-'))
        try:
            result = generate_and_calibrate(
                n_modes=n_modes,
                arch=arch,
                max_epochs=max_epochs,
                check_interval=check_interval,
                checkpoint_interval=checkpoint_interval,
                target_fidelity=target_fidelity,
                verbose=verbose,
                **kwargs,
            )
            results[n_modes] = result
            print(f"\nN={n_modes} completed: fidelity={result['final_fidelity']:.6f}, "
                  f"epochs={result['epochs_trained']}, target_reached={result['target_reached']}")
        except Exception as e:
            print(f"\nN={n_modes} FAILED: {e}")
            results[n_modes] = {"error": str(e)}
    return results


if __name__ == "__main__":
    results = run_multiple_modes(
        mode_list=[6, 12, 24],
        arch="bell",
        max_epochs=5000,
        check_interval=10,
        checkpoint_interval=200,
        target_fidelity=0.99999,
        dtype=torch.float64,
        verbose=False,
    )

    # Print summary
    print(" SUMMARY ".center(60, '='))
    for n_modes, result in results.items():
        if "error" in result:
            print(f"  N={n_modes}: FAILED - {result['error']}")
        else:
            print(f"  N={n_modes}: fid={result['final_fidelity']:.6f}, "
                  f"epochs={result['epochs_trained']}, target={result['target_reached']}")

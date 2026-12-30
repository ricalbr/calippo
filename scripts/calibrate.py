"""Test the calibration from the terminal: train from random phases, and print a table of the results.

    python scripts/calibrate.py bell 6                       # a random chip, with the log of the training
    python scripts/calibrate.py clements 12 --seeds 1 2 3    # several trainings on the same chip, one row each
    python scripts/calibrate.py bell 24 --data data/synthetic_datasets/BELL24/dataset.pkl
    python scripts/calibrate.py clements 6 --data data/clements_6modes_chromium_vienna/20261117_PIC6810.pkl
    python scripts/calibrate.py bell 12 --redundant --data data/bell_12modes_chromium/20250610_CNR12A.pkl

``--redundant`` is for Bell chips with a heater on every waveguide, all with a current: ``N^2`` columns of currents.

Ctrl+C stops the training, keeps its best result and prints the table. Every run has its own folder in
``outputs/calibrations/``, with a calibration and a plot for each seed, and ``results.pkl`` with the table and the
histories. The random chips are in ``outputs/chips/``, and are used again when the same one is asked.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import io
import math
import pathlib
import statistics
import time

import matplotlib.pyplot as plt
import torch

from calippo.calibration import Trainer, TrainingConfig, TrainingPipeline
from calippo.dataloader import DataLoader
from calippo.models import Bell, Clements
from calippo.simulation import generate_synthetic_dataset
from calippo.tools import get_device, save_pickle

MESHES = {"bell": Bell, "clements": Clements}
GOOD = 0.9985  # fidelity that a measured chip must reach


def random_chip(arch: str, n_modes: int, seed: int, redundant: bool) -> pathlib.Path:
    """Dataset of a random chip. The same seed gives the same chip."""
    folder = pathlib.Path("outputs/chips") / str(seed)
    path = folder / "synthetic_datasets" / f"{arch.upper()}{n_modes}{'_REDUNDANT' if redundant else ''}" / "dataset.pkl"
    if not path.exists():
        generate_synthetic_dataset(n_modes, arch=arch, seed=seed, folder=folder, redundant=redundant)
    return path


def calibrate(data: pathlib.Path, seed: int, args: argparse.Namespace, out: pathlib.Path) -> dict:
    """One training from random phases, that saves its calibration and its plot. Returns a row of the table."""
    torch.manual_seed(seed)  # for the choice of the test samples
    mesh = MESHES[args.arch](
        args.n_modes,
        non_linear=True,
        unbalanced_beam_splitters=True,
        dtype=torch.float32,
        device=args.device,
        redundant=args.redundant,
    )
    loader = DataLoader.from_file(data, n_params=mesh.training_parameters, device=args.device)
    config = TrainingConfig(
        target_fidelity=args.target,
        max_epochs=args.epochs,
        check_interval=5,
        seed=seed,
        checkpoint_dir=str(out / f"checkpoints_{seed}"),
    )
    pipeline = TrainingPipeline(Trainer(mesh, config), config)
    reached, interrupted, start = False, False, time.perf_counter()
    try:
        reached, _, _ = pipeline.run(loader)
    except KeyboardInterrupt:
        interrupted = True
    seconds, history = time.perf_counter() - start, pipeline.eval_history
    if pipeline.best_weights is not None:
        mesh.export_calibration(out / f"calibration_{seed}.pkl", pipeline.best_weights)
        plt.close(pipeline.plot_training_results(save_path=str(out / f"training_{seed}.png")))
    return {
        "seed": seed,
        "fidelity": pipeline.best_overall_fidelity if history["epoch"] else math.nan,
        "reached": reached,
        "epochs": history["epoch"][-1] if history["epoch"] else 0,
        "epochs_to_good": next((e for e, f in zip(history["epoch"], history["fid_test"]) if f >= GOOD), None),
        "starts": pipeline.n_starts,
        "repairs": pipeline.n_repairs,
        "seconds": seconds,
        "interrupted": interrupted,
        "history": history,
    }


def print_row(row: dict) -> None:
    good = "never" if row["epochs_to_good"] is None else row["epochs_to_good"]
    note = "interrupted" if row["interrupted"] else "target reached" if row["reached"] else ""
    print(
        f"{row['seed']:>6} {row['fidelity']:>10.6f} {row['epochs']:>7} {good:>10} {row['starts']:>7} "
        f"{row['repairs']:>8} {row['seconds']:>7.0f} s  {note}".rstrip(),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("arch", choices=MESHES)
    parser.add_argument("n_modes", type=int)
    parser.add_argument("--redundant", action="store_true", help="Bell chip with a heater on every waveguide, all on")
    parser.add_argument("--data", type=pathlib.Path, help="dataset, a pickle (default: a random chip)")
    parser.add_argument("--chip", type=int, default=0, help="seed of the random chip")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1], help="seeds of the trainings")
    parser.add_argument("--target", type=float, default=0.99999, help="test fidelity at which a training stops")
    parser.add_argument("--epochs", type=int, default=10_000, help="most epochs of a training")
    parser.add_argument("--device", help="cpu or cuda (default: cuda if there is one)")
    args = parser.parse_args()
    args.device = get_device(args.device)
    if args.n_modes < 2 or args.n_modes % 2:
        parser.error("the number of modes must be even")
    if args.redundant and args.arch != "bell":
        parser.error("--redundant is only for Bell chips")
    if args.data and not args.data.is_file():
        parser.error(f"{args.data} does not exist")

    data = args.data or random_chip(args.arch, args.n_modes, args.chip, args.redundant)
    with contextlib.redirect_stdout(io.StringIO()):
        currents, amplitudes = DataLoader.from_file(data, batch_size=0, device="cpu").get_full_test()
    n_modes, n_heaters = amplitudes.shape[-1], currents.shape[-1]
    if n_modes != args.n_modes:
        parser.error(f"{data} has {n_modes} modes")
    expected = n_modes * (n_modes if args.redundant else n_modes - 1)
    if n_heaters != expected:
        hint = {n_modes**2: ": use --redundant", n_modes * (n_modes - 1): ": leave out --redundant"}.get(n_heaters, "")
        parser.error(f"{data} has the currents of {n_heaters} heaters, not {expected}{hint}")

    now = f"{datetime.datetime.now():%Y%m%d_%H%M%S_%f}"  # with microseconds: runs can start together
    out = pathlib.Path("outputs/calibrations") / f"{args.arch}{args.n_modes}{'_redundant' if args.redundant else ''}_{now}"
    settings = {name: str(value) for name, value in {**vars(args), "data": data}.items()}
    title = f"{args.arch.capitalize()} {args.n_modes}{' redundant' if args.redundant else ''}, {data}, on {args.device}"
    header = f"{'seed':>6} {'fidelity':>10} {'epochs':>7} {f'to {GOOD}':>10} {'starts':>7} {'repairs':>8} {'time':>9}"
    single = len(args.seeds) == 1
    if not single:
        print(f"\n{title}\n{header}", flush=True)

    rows = []
    for seed in args.seeds:
        with contextlib.nullcontext() if single else contextlib.redirect_stdout(io.StringIO()):
            rows.append(calibrate(data, seed, args, out))
        save_pickle(out / "results.pkl", {"settings": settings, "rows": rows})
        if single:
            print(f"\n{title}\n{header}")
        print_row(rows[-1])
        if rows[-1]["interrupted"]:
            break

    done = [row for row in rows if not row["interrupted"]]
    if len(done) > 1:
        fidelity, epochs, seconds = (statistics.median(r[k] for r in done) for k in ("fidelity", "epochs", "seconds"))
        print(f"{'median':>6} {fidelity:>10.6f} {epochs:>7.0f} {'':>10} {'':>7} {'':>8} {seconds:>7.0f} s")
    print(f"Saved in {out}")


if __name__ == "__main__":
    main()

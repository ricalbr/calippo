"""Figure of guide.rst: calibrates a simulated Bell chip with 12 modes (about a minute) and draws its fidelity.

Usage: python docs/make_training_figure.py
"""

import pathlib
import tempfile

import matplotlib.pyplot as plt
import torch

from calippo.calibration import Trainer, TrainingConfig, TrainingPipeline
from calippo.dataloader import DataLoader
from calippo.models import Bell
from calippo.simulation import generate_synthetic_dataset

INK, MUTED, GRID, BLUE = "#1f2430", "#6b7280", "#e5e7eb", "#2563eb"


def calibrate():
    """Histories of the training, and the epochs that free some parameters: ``{epoch: names}``."""
    with tempfile.TemporaryDirectory() as folder:
        _, dataset = generate_synthetic_dataset(12, arch="bell", seed=42, folder=folder)
        chip = Bell(12, non_linear=True, unbalanced_beam_splitters=True, dtype=torch.float32, verbose=False)
        config = TrainingConfig(seed=1, check_interval=5, checkpoint_dir=folder)
        pipeline = TrainingPipeline(Trainer(chip, config), config)
        unfreeze, freed = pipeline._unfreeze, {}

        def state():
            return pipeline.trainer.structure is None, chip.sigma.requires_grad, chip.nl_factor.requires_grad

        def record(*args, **kwargs):
            before = state()
            unfreeze(*args, **kwargs)
            names = [
                name for name, old, new in zip(("cross-talk", "splitting", "non-linear"), before, state()) if new > old
            ]
            if names:
                freed[pipeline.eval_history["epoch"][-1]] = names

        pipeline._unfreeze = record
        pipeline.run(DataLoader.from_file(dataset, n_params=chip.training_parameters))
    return pipeline.eval_history, freed


def draw(history, freed, path):
    plt.rcParams.update(
        {"font.family": "sans-serif", "font.size": 10, "svg.fonttype": "path", "svg.hashsalt": "calippo"}
    )
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    epochs, error = history["epoch"], [max(1 - f, 1e-6) for f in history["fid_test"]]
    ax.semilogy(epochs, error, color=BLUE, lw=2, solid_capstyle="round")
    ax.set(xlim=(0, epochs[-1] * 1.02), ylim=(5e-6, 0.4), xlabel="epoch", ylabel="1 - fidelity, test samples")
    ax.axhline(1e-5, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(4, 1.15e-5, "target, 0.99999", color=MUTED, va="bottom")

    start = next(epoch for epoch, names in freed.items() if "cross-talk" in names)
    ax.axvspan(0, start, color=BLUE, alpha=0.07, lw=0)
    ax.text(start / 2, 6e-5, "cross-talk:\ntwo numbers", color=INK, ha="center", va="center")
    ax.text((start + epochs[-1]) / 2, 0.16, "cross-talk: the whole matrix", color=INK, ha="center", va="center")
    for epoch, names in freed.items():
        y = error[epochs.index(epoch)]
        ax.plot(epoch, y, "o", ms=8, color=BLUE, mec="white", mew=2, zorder=3)
        ax.annotate("+ " + ", ".join(names), (epoch, y), (10, 6), textcoords="offset points", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, which="both")
    fig.savefig(path, metadata={"Date": None})


if __name__ == "__main__":
    folder = pathlib.Path(__file__).parent / "figures"
    folder.mkdir(exist_ok=True)
    draw(*calibrate(), folder / "training.svg")

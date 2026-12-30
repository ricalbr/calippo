# calippo
**CALI**bration of **P**hotonics **P**r**O**cessors

Digital twins of universal photonic processors, in PyTorch. A processor is a mesh of Mach-Zehnder interferometers with one heater per phase. calippo learns, from pairs of (heater currents, measured output powers), everything needed to predict the chip and to control it: static phases, thermal cross-talk, non-linear response of the heaters and splitting ratios.

- Two meshes, **Clements** and **Bell**, with an even number of modes.
- From random phases to an amplitude fidelity of 0.99999 on simulated chips, up to 32 modes for Bell and 24 for Clements, and 0.9990 to 0.9998 on three measured chromium chips with 6 modes.
- The same code on CPU and GPU, in `float32` or `float64`.

How it works, and what to do when a calibration does not converge: [docs/guide.rst](docs/guide.rst).

## Installation

Python 3.10 or higher and [git](https://git-scm.com/downloads). Create an environment and activate it.

Linux and macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Then, on every system:

```bash
pip install git+https://github.com/ricalbr/calippo.git
```

This also installs PyTorch. To train on an NVIDIA GPU on Windows, install [PyTorch with CUDA](https://pytorch.org/get-started/locally/) before calippo: the default there is for CPU only. On macOS calippo runs on the CPU.

## Control: from a unitary to the currents

```python
from calippo.models import Bell
from calippo.tools import amplitude_fidelity, get_haar_unitary

chip = Bell(n_modes=6, non_linear=True, unbalanced_beam_splitters=True)
# chip.load_calibration("calibrated_bell_6.pkl")   # a real chip, instead of the ideal one

target = get_haar_unitary(6, batch_size=10)        # (10, 6, 6)
currents = chip.currents_from_phases(chip.phases_from_U(target))   # (10, 30), in mA
print(amplitude_fidelity(target, chip(currents)).mean())           # 1.0
```

`chip(currents)` returns the amplitudes `|U|`, because a power measurement does not see the phases of the light: compare it with `amplitude_fidelity`. The complex matrix is `chip.U_from_phases(phases)`, equal to the target up to phases at the inputs and at the outputs.

## Calibration: from the measurements to the chip

This example simulates a chip, then calibrates it from random phases. It takes less than a minute on a laptop.

```python
import torch
from calippo.calibration import Trainer, TrainingConfig, TrainingPipeline
from calippo.dataloader import DataLoader
from calippo.models import Bell
from calippo.simulation import generate_synthetic_dataset

_, dataset = generate_synthetic_dataset(n_modes=6, arch="bell", seed=0, folder="outputs")

chip = Bell(n_modes=6, non_linear=True, unbalanced_beam_splitters=True, dtype=torch.float32)
config = TrainingConfig(target_fidelity=0.99999, seed=1)
loader = DataLoader.from_file(dataset, n_params=chip.training_parameters)
pipeline = TrainingPipeline(Trainer(chip, config), config)
reached, epoch, fidelity = pipeline.run(loader)

chip.export_calibration("calibrated_bell_6.pkl", state_dict=pipeline.best_weights)
pipeline.export_stats("training_stats.json")
pipeline.plot_training_results("training.png")
```

The defaults of `TrainingConfig` work for every number of modes. To continue an interrupted training, pass a checkpoint: `pipeline.run(loader, resume_from="checkpoints/...pkl")`.

**Your own measurements** go in a pickled dictionary of tensors, for `S` samples and `N` modes:

| key | shape | content |
|---|---|---|
| `currents` | `(S, N(N-1))` | mA, one column per heater position, also the unused ones. `(S, N²)` for a redundant Bell chip, see below |
| `u_exp` | `(S, N, N)` | measured **powers** (not amplitudes): row = output, column = input |
| `u_the` | `(S, N, N)` | optional: complex target, only used for a number in the log |

`scripts/calibrate_synthetic.py` runs several sizes one after the other and writes a report for each.

## Meshes

| | Clements | Bell |
|---|---|---|
| Reference | [Optica 3, 1460 (2016)](https://doi.org/10.1364/OPTICA.3.001460) | [APL Photonics 6, 070804 (2021)](https://doi.org/10.1063/5.0053421) |
| Heaters of an interferometer | one inside, one in front | two inside, one per arm |
| Layers of heaters | 2N | N |
| Cross-talk coefficients, N = 6 / 24 | 143 / 50 942 | 113 / 11 903 |

Both have `N(N-1)` heater positions, of which `(N-1)²` change the output powers, and share the calibration file format.

**Bell chips with a heater on every waveguide.** `Bell(n_modes, redundant=True)` has `N²` heaters, all with a current. The mesh does not need the added ones, but their heat changes the phases of the others. Everything else is the same: training, calibration files, and `currents_from_phases`, which leaves the added heaters at 0. With the default, `redundant=False`, the chip has `N(N-1)` heaters and the unused ones must be off.

## Scripts

In a clone of the repository, `scripts/calibrate.py` tests the calibration from the terminal and prints a table of the results:

```bash
python scripts/calibrate.py bell 6                       # a random chip
python scripts/calibrate.py clements 12 --seeds 1 2 3    # several trainings on the same chip
python scripts/calibrate.py clements 6 --data data/clements_6modes_chromium_vienna/20261117_PIC6810.pkl
python scripts/calibrate.py bell 12 --redundant --data data/bell_12modes_chromium/20250610_CNR12A.pkl
```

## Development

```bash
git clone https://github.com/ricalbr/calippo.git
cd calippo
pip install -e ".[testing]"
pytest
```

## License

[GNU AGPL v3](LICENSE) or later. You can use, study, change and share calippo. Who distributes a copy or a modified version, or offers it as a service on a network, must give its source code under the same license.

## Issues

To request features or report bugs, please open an issue [here](https://github.com/ricalbr/calippo/issues).

# calippo
**CALI**bration of **P**hotonics **P**r**O**cessors

A Python library for digital twin modeling, calibration, and control of universal photonic processors based on rectangular Mach–Zehnder interferometer meshes. Supports both Clements and Bell architectures with full thermal cross-talk modeling, non-linear phase shifters, and unbalanced beam splitters.

## Installation

### Requirements
- Python 3.9 or higher
- pip 23.0 or higher

### Quick Install 

#### Linux/macOS
```bash
python -m venv .venv
source .venv/bin/activate
pip install git+https://github.com/ricalbr/calippo.git
```

#### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install git+https://github.com/ricalbr/calippo.git
```

**Note:** For GPU-accelerated training, install PyTorch with CUDA before installing `calippo`. Follow the instructions on the PyTorch website.

### Verify Installation

```bash
python -c "import calippo; from calippo.models import Bell, Clements; from calippo.tools import get_haar_unitary; print('calippo installed successfully')"
```

## Usage

### Basic Example — Digital Twin Inference

Create a processor, decompose a unitary, and verify fidelity:

```python
import torch
from calippo.models import Bell
from calippo.tools import get_haar_unitary, fidelity, get_device

# Select device (CUDA if available)
device = get_device()

# Create a 6-mode Bell processor
processor = Bell(
    n_modes=6,
    non_linear=True,
    unbalanced_beam_splitters=True,
    dtype=torch.float64,
    device=device,
)

# Generate a random target unitary (batched: 1 sample, 6×6)
U_target = get_haar_unitary(6, batch_size=1).to(device)

# Decompose to phases and convert to currents
phases = processor.phases_from_U(U_target)
currents = processor.currents_from_phases(phases)

# Forward propagation
U_reconstructed = processor(currents)

# Check fidelity
print(f"Fidelity: {fidelity(U_target, U_reconstructed).item():.6f}")
```

### Training/Calibration Pipeline

Calibrate a processor from data using the training pipeline:

```python
import torch
from calippo.models import Bell
from calippo.calibration import TrainingConfig, Trainer, TrainingPipeline
from calippo.dataloader import DataLoader
from calippo.tools import get_device

device = get_device()

processor = Bell(
    n_modes=6,
    non_linear=True,
    unbalanced_beam_splitters=True,
    dtype=torch.float64,
    device=device,
)

config = TrainingConfig(
    seed=42,
    max_epochs=20000,
    target_fidelity=0.999,
    check_interval=250,
    xt_check_interval=2000,
)

# Load dataset using new unified DataLoader API
loader = DataLoader.from_file(
    data_filepath='data/synthetic_datasets/BELL6/dataset.pkl',
    train_ratio=config.train_ratio,
    model=processor,
    device=device,
)

trainer = Trainer(processor, config)
pipeline = TrainingPipeline(trainer, config)

success, final_epoch, best_fid = pipeline.run(loader)

# Export best model weights
if pipeline.best_weights:
    processor.export_calibration('calibrated_bell_6.pkl', state_dict=pipeline.best_weights)

# Export training statistics
pipeline.export_stats(save_path='training_stats.json')

# Plot training results
pipeline.plot_training_results(save_path='training_results.png')
```


## Documentation

Full documentation is available [here](https://calippo.readthedocs.io/en/latest/).

## Architectures

| Architecture | Reference | Mixing Layers | Phase Remapping |
|-------------|-----------|---------------|-----------------|
| **Clements** | [Optica 3, 1460 (2016)](https://doi.org/10.1364/OPTICA.3.001460) | 2N | None (identity) |
| **Bell** | [APL Photonics 6, 070804 (2021)](https://doi.org/10.1063/5.0055478) | N+1 | Clements → Bell via `phase_map` |

Both share the same parameter structure and calibration file format.

## License

MIT License — see [LICENSE](LICENSE) for details.

## Issues

To request features or report bugs, please open an issue [here](https://github.com/ricalbr/calippo/issues).
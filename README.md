# calippo
**CALI**bration of **P**hotonics **P**r**O**cessors

A Python library for digital twin modeling, calibration, and control of universal photonic processors based on rectangular Mach–Zehnder interferometer meshes. Supports both Clements and Bell architectures with full thermal cross-talk modeling, non-linear phase shifters, and unbalanced beam splitters.

## Installation

### Requirements
- Python 3.9 or higher
- pip 23.0 or higher

### Quick Install (Linux/macOS/Windows)

```bash
# Create a virtual environment
python -m venv .venv

# Activate it
# Linux/macOS:
source .venv/bin/activate
# Windows (Command Prompt):
.venv\Scripts\activate.bat
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# Install calippo with core dependencies
pip install git+https://github.com/ricalbr/calippo.git
```

### Install with CUDA Support (GPU Acceleration)

For GPU-accelerated training, install PyTorch with CUDA before installing calippo:

```bash
# CUDA 12.1 (recommended for most modern GPUs)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8 (older GPUs)
pip install torch --index-url https://download.pytorch.org/whl/cu118

# CPU-only (if no GPU available)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Then install calippo
pip install git+https://github.com/ricalbr/calippo.git
```

### Install with Optional Dependencies

```bash
# Development tools (testing, linting, formatting)
pip install "git+https://github.com/ricalbr/calippo.git[dev]"

# Documentation build tools
pip install "git+https://github.com/ricalbr/calippo.git[docs]"

# Hardware control (Lfiber Switch, Qontrol Q8iv, Santec OPM150)
pip install "git+https://github.com/ricalbr/calippo.git[control]"

# All optional dependencies
pip install "git+https://github.com/ricalbr/calippo.git[dev,docs,control]"
```

### Editable Install (for Development)

```bash
git clone https://github.com/ricalbr/calippo.git
cd calippo
pip install -e ".[dev,docs,control]"
```

### Verify Installation

```bash
python -c "import calippo; from calippo.models import Bell, Clements; from calippo.tools import get_haar_unitary; print('calippo installed successfully')"
```

## Usage

Basic example — create a processor, decompose a unitary, and verify fidelity:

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

Training/calibration pipeline example:

```python
from calippo.models import Bell
from calippo.calibration import TrainingConfig, Trainer, TrainingPipeline, load_data
import torch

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
    optimizer='adam',
    loss='phase_aware',
    fidelity_weight=0.5,
    phase_weight=0.3,
)

# Load synthetic dataset (or your experimental data)
train_data, test_data = load_data(
    'data/synthetic_datasets/bell_6modes_random_data.pkl',
    train_ratio=config.train_ratio,
    device=device,
)

trainer = Trainer(processor, config)
pipeline = TrainingPipeline(trainer, config)

success, epochs, best_fid = pipeline.run(train_data, test_data)

if pipeline.best_weights:
    processor.export_calibration('calibrated_bell_6.pkl', state_dict=pipeline.best_weights)

pipeline.plot_training_results(save_path='training_results.png')
```

## Documentation

Full documentation is available at: https://ricalbr.github.io/calippo

Or build locally:

```bash
pip install "git+https://github.com/ricalbr/calippo.git[docs]"
cd docs
make html
# Open docs/_build/html/index.html in your browser
```

## Architectures

| Architecture | Reference | Mixing Layers | Phase Remapping |
|-------------|-----------|---------------|-----------------|
| **Clements** | Optica 3.12 (2016): 1460–1465 | 2N | None (identity) |
| **Bell** | APL Photonics 6.7 (2021): 070804 | N+1 | Clements → Bell via `phase_map` |

Both share the same parameter structure and calibration file format.

## Citation

If you use calippo in your research, please cite:

```bibtex
@software{calippo,
  title = {calippo: CALIbration of Photonics Processors},
  author = {Ceccarelli, Francesco},
  year = {2026},
  url = {https://github.com/ricalbr/calippo},
}
```

## License

MIT License — see [LICENSE](LICENSE) for details.

## Issues

To request features or report bugs, please open an issue [here](https://github.com/ricalbr/calippo/issues).

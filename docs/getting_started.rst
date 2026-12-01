Getting Started
===============

This guide walks you through the basic concepts and workflows of calippo.

Core Concepts
-------------

Digital Twin
^^^^^^^^^^^^

A **digital twin** is a differentiable software model that mirrors the physical behavior of a
photonic processor. In calippo, the :class:`calippo.models.Mesh` base class and its subclasses
:class:`calippo.models.Bell` and :class:`calippo.models.Clements` implement this concept.

Each mesh maintains learnable parameters:

* **static_phases** — Fixed phase offsets (rad) for each phase shifter
* **xtalk** — Thermal cross-talk matrix (rad/mA²) encoding how heater currents affect neighboring phases
* **nl_factor** — Quartic non-linear coefficient (rad/mA⁴) for current-to-phase response
* **sigma** — Beam splitter angles (rad) for unbalanced MZIs

Parameter Count
^^^^^^^^^^^^^^^

For an *N*-mode processor:
- Number of phase shifters: :math:`P = N(N-1)`
- Used phase shifters: :math:`(N-1)^2` (some are redundant in the rectangular mesh)
- Cross-talk matrix: :math:`P \times P` (sparse, structured by architecture)
- Beam splitters: :math:`P/2` angles

Supported Architectures
^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Architecture
     - Reference
     - Key Characteristics
   * - **Clements**
     - Optica 3.12 (2016): 1460–1465
     - Rectangular mesh, analytical decomposition, 2N mixing layers
   * - **Bell**
     - APL Photonics 6.7 (2021): 070804
     - Rectangular mesh with phase remapping, N+1 mixing layers

Installation
------------

Development Install
^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   git clone https://github.com/ricalbr/calippo.git
   cd calippo
   pip install -e .

Dependencies
^^^^^^^^^^^^

Core dependencies are installed automatically:

.. code-block:: text

   torch>=2.0
   numpy>=1.21
   scipy>=1.7
   matplotlib>=3.5

For hardware control (:mod:`calippo.control`), additional dependencies are required:

.. code-block:: text

   fastruments>=0.1.0  # Lfiber Switch, Qontrol Q8iv, Santec OPM150

Basic Usage
-----------

Creating a Processor
^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   import torch
   from calippo.models import Bell, Clements

   # Bell mesh (recommended for calibration work)
   bell = Bell(
       n_modes=6,
       calibration_file=None,        # or path to .pkl calibration
       non_linear=True,              # enable quartic non-linearity
       unbalanced_beam_splitters=True,  # learn sigma angles
       device='cuda',                # 'cuda' or 'cpu'
       dtype=torch.float64,          # torch.float32 or torch.float64
   )

   # Clements mesh
   clements = Clements(
       n_modes=6,
       non_linear=False,
       unbalanced_beam_splitters=False,
       dtype=torch.float64,
   )

Loading Calibration
^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   # Load from calibration file
   processor = Bell(n_modes=6, calibration_file='path/to/calibration.pkl')

   # Or load into existing model
   processor.load_calibration('path/to/calibration.pkl')

   # Export calibration
   processor.export_calibration('output_calibration.pkl')

Forward Propagation
^^^^^^^^^^^^^^^^^^^

The forward pass takes currents (mA) and returns optical power matrices :math:`|U|^2`:

.. code-block:: python

   # Single sample: (n_phases,)
   currents = torch.rand(processor.n_phases) * 10.0  # 0-10 mA
   U_mag = processor(currents)  # Returns (n_modes, n_modes)

   # Batch: (B, n_phases)
   batch_currents = torch.rand(100, processor.n_phases) * 10.0
   U_mag_batch = processor(batch_currents)  # Returns (100, n_modes, n_modes)

Unitary Decomposition
^^^^^^^^^^^^^^^^^^^^^

Convert target unitaries to phase shifter currents:

.. code-block:: python

   from calippo.tools import get_haar_unitary, make_real_border, fidelity

   # Generate target unitary
   U_target = get_haar_unitary(6, batch_size=10)
   U_target, _, _ = make_real_border(U_target)  # Make real-bordered for decomposition

   # Decompose to phases
   phases = processor.phases_from_U(U_target)  # (10, n_phases)

   # Convert phases to currents (compensates cross-talk & non-linearity)
   currents = processor.currents_from_phases(phases)  # (10, n_phases)

   # Verify
   U_reconstructed = processor.U_from_phases(phases)
   print(f"Mean fidelity: {fidelity(U_target, U_reconstructed).mean():.6f}")

Phase-Current Conversion
^^^^^^^^^^^^^^^^^^^^^^^^

Direct conversion without full propagation:

.. code-block:: python

   # Currents -> Phases
   phases = processor.phases_from_currents(currents)

   # Phases -> Currents (inverse, with cross-talk compensation)
   currents = processor.currents_from_phases(phases)

   # Phases -> Unitary amplitudes
   U_mag = processor.U_from_phases(phases)

Working with Data
-----------------

Dataset Format
^^^^^^^^^^^^^^

Calibration datasets are stored as pickle files with keys:

.. code-block:: python

   {
       'u_the': torch.Tensor,   # (B, N, N) complex theoretical unitaries
       'u_exp': torch.Tensor,   # (B, N, N) experimental power matrices |U|^2
       'currents': torch.Tensor, # (B, P) applied currents in mA
   }

Loading Data
^^^^^^^^^^^^

.. code-block:: python

   from calippo.calibration import load_data

   train_data, test_data = load_data(
       'data/synthetic_datasets/bell_6modes_random_data.pkl',
       train_ratio=0.8,
       device='cuda'
   )

   # train_data = (currents_train, u_exp_train)
   # test_data = (currents_test, u_exp_test)

Training / Calibration
----------------------

The calibration pipeline in :mod:`calippo.calibration` provides a complete training workflow:

.. code-block:: python

   from calippo.models import Bell
   from calippo.calibration import TrainingConfig, Trainer, TrainingPipeline, load_data

   # Configuration
   config = TrainingConfig(
       seed=42,
       max_epochs=50000,
       target_fidelity=0.9999,
       check_interval=250,
       xt_check_interval=2000,
       optimizer='adam',
       loss='phase_aware',
       fidelity_weight=0.5,
       phase_weight=0.3,
       nl_unfreeze_fid=0.95,
       sigma_unfreeze_fid=0.90,
       checkpoint_interval=1000,
       checkpoint_dir='checkpoints/',
   )

   # Model
   processor = Bell(n_modes=6, non_linear=True, unbalanced_beam_splitters=True)

   # Data
   train_data, test_data = load_data('path/to/dataset.pkl')

   # Training
   trainer = Trainer(processor, config)
   pipeline = TrainingPipeline(trainer, config)

   success, epochs, best_fid = pipeline.run(train_data, test_data)

   # Save best calibration
   processor.export_calibration('best_calibration.pkl', state_dict=pipeline.best_weights)

   # Plot results
   pipeline.plot_training_results(save_path='training_curves.png', show=True)

Key Training Features
^^^^^^^^^^^^^^^^^^^^^

* **Physics-informed initialization**: Batch-aware analytical decomposition on theoretical unitaries (>80% initial fidelity)
* **LR Finder**: Automatic learning rate selection via range test (optimized for CPU/float64)
* **Curriculum learning**: Freezes non-linear factors and sigma until fidelity thresholds (nl=0.95, sigma=0.90)
* **Crosstalk repair**: Mesh-aware detection with soft correction and hysteresis (eliminates loss spikes)
* **Escape logic**: Restarts from best weights with LR reset on stagnation
* **Checkpointing**: Full state (model, optimizer, scheduler, history) saved periodically
* **Reproducibility**: Seeded initialization with deterministic CUDA ops
* **Differential learning rates**: Per-parameter-group LRs (static_phases=1x, xtalk=0.5x, nl_factor=0.1x, sigma=0.1x)
* **Cosine annealing with warm restarts**: Adaptive LR scheduling (T_0=1000, T_mult=2)

Hardware Control
----------------

For physical device characterization, :class:`calippo.control.UniversalPhotonicProcessor`
integrates with Switch, OPM, and Qontrol hardware:

.. code-block:: python

   from calippo.control import UniversalPhotonicProcessor

   upp = UniversalPhotonicProcessor(
       num_modes=6,
       mesh_type='bell',
       wavelength_nm=1550,
       imax=20.0,
       vmax=5.0,
       switch_resource='USB0::0x1313::0x804A::M00000001::INSTR',
       q8iv_resource='/dev/ttyUSB0',
   )

   # Measure power matrix
   power_matrix = upp.measure_power_matrix()

   # Measure unitary (Sinkhorn normalized)
   unitary = upp.measure_unitary_matrix()

   # Measure shifter resistances
   resistances = upp.measure_shifter_resistances(test_current=2.0)

   # Apply currents
   upp.set_shifter_currents(currents_numpy_array)

   upp.close()

Next Steps
----------

* :doc:`models` — Detailed architecture documentation
* :doc:`calibration` — Training pipeline and configuration reference
* :doc:`tools` — Utility functions for data processing and metrics
* :doc:`control` — Hardware control interface
* :doc:`examples/basic_usage` — Complete working examples
Calibration Pipeline
====================

The :mod:`calippo.calibration` module provides a complete training pipeline for calibrating
digital twin models against experimental data.

Module Structure
----------------

.. code-block:: text

   calippo.calibration
   ├── TrainingConfig       # Dataclass for all hyperparameters
   ├── linear_init_parameters()  # Physics-informed L-BFGS pre-conditioning
   ├── apply_constraints()       # Enforce physical parameter constraints
   ├── lr_finder()               # Learning rate range test
   ├── reinitialize_model_parameters()  # Random reinitialization
   ├── CrosstalkManager          # Anomaly detection & correction
   ├── Trainer                   # Single-epoch training loop
   ├── TrainingPipeline          # Full training orchestration
   └── load_data()               # Dataset loading & preprocessing

Configuration
-------------

.. autoclass:: calippo.calibration.TrainingConfig
   :members:
   :undoc-members:
   :show-inheritance:

All training hyperparameters are centralized in the :class:`TrainingConfig` dataclass:

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Parameter
     - Default
     - Description
   * - **Reproducibility**
     -
     -
   * - ``seed``
     - 42
     - Random seed for torch, numpy, CUDA
   * - **Data Split**
     -
     -
   * - ``train_ratio``
     - 0.8
     - Fraction of data for training
   * - ``current_2pi``
     - 10.0
     - Current (mA) for 2π phase shift (initialization scaling)
   * - **Stopping Criteria**
     -
     -
   * - ``target_fidelity``
     - 0.9999
     - Stop when test fidelity reaches this
   * - ``max_epochs``
     - 50000
     - Maximum training epochs
   * - ``check_interval``
     - 250
     - Evaluation frequency (epochs)
   * - **Stagnation & Escape**
     -
     -
   * - ``escape_patience``
     - 500
     - Epochs without improvement before escape
   * - ``max_escape_attempts``
     - 10
     - Maximum escape restarts
   * - ``min_loss_rel_delta``
     - 0.01
     - Relative loss improvement threshold
   * - ``xt_check_interval``
     - 1000
     - Crosstalk check frequency (0=disabled)
   * - **Optimization**
     -
     -
   * - ``initial_lr``
     - 1e-3
     - Initial LR (overridden by LR finder)
   * - ``lr_scheduler_patience``
     - 200
     - ReduceLROnPlateau patience
   * - ``lr_scheduler_factor``
     - 0.5
     - LR reduction factor
   * - ``optimizer``
     - 'adam'
     - 'adam', 'adam+lbgs', 'cosine', 'onecycle'
   * - ``max_lr``
     - 1.0
     - Upper bound for LR finder
   * - **Loss Function**
     -
     -
   * - ``loss``
     - 'hybrid'
     - 'mse', 'fidelity', 'hybrid'
   * - ``fidelity_weight``
     - 0.5
     - Weight for fidelity term in hybrid loss
   * - **Curriculum Learning**
     -
     -
   * - ``nl_unfreeze_fid``
     - 0.99
     - Fidelity threshold to unfreeze nl_factor
   * - ``sigma_unfreeze_fid``
     - 0.98
     - Fidelity threshold to unfreeze sigma
   * - **Checkpointing**
     -
     -
   * - ``checkpoint_interval``
     - 1000
     - Checkpoint save frequency (epochs)
   * - ``checkpoint_dir``
     - 'checkpoints/'
     - Checkpoint directory
   * - **Other**
     -
     -
   * - ``grad_clip_norm``
     - 1.0
     - Gradient clipping max norm
   * - ``use_amp``
     - False
     - Mixed precision (float32 forward)

Training Pipeline
-----------------

.. autoclass:: calippo.calibration.TrainingPipeline
   :members:
   :undoc-members:
   :show-inheritance:

The :class:`TrainingPipeline` orchestrates the complete calibration workflow:

1. **Seed setting** for reproducibility
2. **Checkpoint resume** (optional)
3. **Physics-informed initialization** using analytical decomposition
4. **LR Finder** for optimal learning rate
5. **Training loop** with:
   - Curriculum learning (unfreeze nl_factor, sigma)
   - Periodic crosstalk anomaly detection & repair
   - Stagnation escape with LR restart
   - Checkpointing
6. **Best weights restore** on completion

Usage Example
^^^^^^^^^^^^^

.. code-block:: python

   from calippo.models import Bell
   from calippo.calibration import (
       TrainingConfig, Trainer, TrainingPipeline, load_data
   )

   # Model
   processor = Bell(
       n_modes=6,
       non_linear=True,
       unbalanced_beam_splitters=True,
       dtype=torch.float64,
   )

   # Config
   config = TrainingConfig(
       max_epochs=20000,
       target_fidelity=0.999,
       check_interval=100,
       xt_check_interval=500,
       seed=42,
   )

   # Data
   train_data, test_data = load_data(
       'data/synthetic_datasets/bell_6modes_random_data.pkl',
       train_ratio=config.train_ratio,
       device='cuda'
   )

   # Train
   trainer = Trainer(processor, config)
   pipeline = TrainingPipeline(trainer, config)

   success, epochs, best_fid = pipeline.run(
       train_data, test_data,
       data_filepath='data/synthetic_datasets/bell_6modes_random_data.pkl'
   )

   # Export best calibration
   if pipeline.best_weights:
       processor.export_calibration(
           'calibrated_bell_6.pkl',
           state_dict=pipeline.best_weights
       )

   # Plot results
   pipeline.plot_training_results(save_path='training_results.png')

Physics-Informed Initialization
-------------------------------

Instead of random initialization, the pipeline uses analytical decomposition on a
reference unitary to set initial ``static_phases``:

.. code-block:: python

   def _physics_informed_init(self, i_train, u_train, data_filepath):
       # Load theoretical unitary from data file
       u_ref = data['u_the'][0]  # First sample (guaranteed unitary)
       u_ref = make_real_border(u_ref.unsqueeze(0))[0].squeeze(0)

       # Decompose to get target phases
       phases_target = model.phases_from_U(u_ref)

       # With ideal diagonal crosstalk, phases ≈ static_phases
       ideal_xtalk = torch.eye(P) * (2π / current_2pi²)
       model.static_phases.copy_(phases_target)
       model.xtalk.copy_(ideal_xtalk)

This provides a physically meaningful starting point close to the solution basin.

LR Finder
---------

.. autofunction:: calippo.calibration.lr_finder

The LR finder performs a classic learning rate range test:

1. Saves model/optimizer state
2. Ramps LR exponentially from ``init_lr`` (1e-7) to ``max_lr`` (1.0) over ``steps`` (100)
3. Records loss at each step
4. Finds steepest descent point *before* loss divergence (noise onset)
5. Restores original state and returns optimal LR

.. code-block:: python

   opt_lr = lr_finder(
       model=processor,
       optimizer=optimizer,
       criterion=criterion,
       i_train=currents_train,
       u_target_train=u_exp_train,
       init_lr=1e-7,
       max_lr=1.0,
       steps=100,
       plot_result=False,
   )

Curriculum Learning
-------------------

Parameters are progressively unfrozen as fidelity improves:

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Parameter
     - Threshold
     - Behavior
   * - ``nl_factor``
     - ``nl_unfreeze_fid`` (0.99)
     - Frozen at 0 until fidelity > threshold, then unfrozen
   * - ``sigma``
     - ``sigma_unfreeze_fid`` (0.98)
     - Frozen at π/4 until fidelity > threshold, then unfrozen

This prevents early optimization from corrupting sensitive non-linear parameters.

Crosstalk Manager
-----------------

.. autoclass:: calippo.calibration.CrosstalkManager
   :members:
   :undoc-members:
   :show-inheritance:

The :class:`CrosstalkManager` detects and corrects anomalous cross-talk coefficients
using per-row statistics with hysteresis:

**Detection Thresholds:**

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Threshold
     - Default
     - Description
   * - ``DIAG_TOLERANCE``
     - 2.00
     - Max diagonal deviation from row median (200%)
   * - ``OFFDIAG_LIMIT``
     - 2.00
     - Max off-diagonal as fraction of row median (200%)
   * - ``OFFDIAG_RESET``
     - 0.10
     - Value to reset offending off-diagonals to
   * - ``MIN_VIOLATIONS``
     - 3
     - Consecutive violations before reset (hysteresis)
   * - ``ABS_DIAG_MIN``
     - 1e-4
     - Absolute minimum for diagonal entries
   * - ``ABS_OFFDIAG_MAX``
     - 1.0
     - Absolute maximum for off-diagonal entries

**Repair Process:**

1. Analyze per-row median of diagonal entries
2. Flag diagonals deviating >200% from median or <1e-4
3. Flag off-diagonals >200% of row median or >1.0 absolute
4. Track violations across epochs (hysteresis)
5. Reset confirmed anomalies: off-diagonals → 10% of median, diagonals → median
6. Re-randomize corresponding static phases
7. Optionally restart optimizer with LR finder's optimal LR

Trainer
-------

.. autoclass:: calippo.calibration.Trainer
   :members:
   :undoc-members:
   :show-inheritance:

The :class:`Trainer` handles single-epoch training with:

* Fused Adam optimizer (CUDA)
* ReduceLROnPlateau scheduler
* Optional AMP (float32 forward, float64 accumulation)
* Gradient clipping
* Physical constraint enforcement after each step

Data Loading
------------

.. autofunction:: calippo.calibration.load_data

Loads and preprocesses experimental datasets:

.. code-block:: python

   train_data, test_data = load_data(
       'data/dataset.pkl',
       train_ratio=0.8,
       device='cuda'
   )

   # Returns: ((currents_train, u_exp_train), (currents_test, u_exp_test))
   # currents: (B, P) in mA
   # u_exp: (B, N, N) amplitude matrices |U|

Preprocessing applied:
1. ``make_real_border`` on theoretical unitaries (u_the)
2. ``sqrt(sinkhorn(u_exp))`` on experimental power matrices
3. Contiguous 80/20 split (no shuffling)

Checkpointing
-------------

Checkpoints save full training state to CPU tensors:

.. code-block:: python

   checkpoint = {
       'epoch': int,
       'model_state': dict,           # CPU tensors
       'optimizer_state': dict,
       'scheduler_state': dict,
       'best_fidelity': float,
       'best_weights': dict,          # CPU tensors
       'loss_history': dict,
       'eval_history': dict,
       'xtalk_history': dict,
       'config': TrainingConfig,
   }

Resuming:
.. code-block:: python

   success, epochs, best_fid = pipeline.run(
       train_data, test_data,
       resume_from='checkpoints/checkpoint_epoch_5000.pkl',
       data_filepath='data/dataset.pkl'
   )

Plotting Results
----------------

.. automethod:: calippo.calibration.TrainingPipeline.plot_training_results

Generates a 3-panel figure:

1. **Fidelity**: Train/test fidelity curves + target line
2. **Loss & LR**: Log-scale loss + learning rate (twin axis)
3. **Crosstalk Repairs**: Bar chart of ill-elements fixed per epoch

.. code-block:: python

   pipeline.plot_training_results(
       save_path='training_results.png',
       show=True
   )

Calibration File Format
-----------------------

Calibration pickle files contain:

.. code-block:: python

   {
       'N': int,                    # Number of modes
       'n_heaters': int,            # Number of phase shifters (P)
       'static_phases': np.ndarray, # (P,) rad
       'xt_matrix': np.ndarray,     # (P, P) rad/mA²
       'nl_factor': np.ndarray,     # (P,) rad/mA⁴
       'sigma': np.ndarray,         # (P/2,) rad
   }

The :meth:`Mesh.export_calibration` and :meth:`Mesh.load_calibration` methods handle
masking and device/dtype conversion automatically.
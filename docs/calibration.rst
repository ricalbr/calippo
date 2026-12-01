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
     - 2000
     - Crosstalk check frequency (0=disabled)
   * - **Optimization**
     -
     -
   * - ``initial_lr``
     - 1e-3
     - Initial LR (overridden by LR finder)
   * - ``optimizer``
     - 'adam'
     - 'adam', 'adam+lbgs', 'cosine', 'onecycle'
   * - ``max_lr``
     - 1.0
     - Upper bound for LR finder search
   * - ``lr_scheduler_patience``
     - 200
     - ReduceLROnPlateau patience (adam optimizer)
   * - ``lr_scheduler_factor``
     - 0.5
     - ReduceLROnPlateau factor (adam optimizer)
   * - **Differential Learning Rates**
     -
     -
   * - ``lr_mult_xtalk``
     - 0.5
     - LR multiplier for xtalk (relative to static_phases)
   * - ``lr_mult_nl``
     - 0.1
     - LR multiplier for nl_factor (relative to static_phases)
   * - ``lr_mult_sigma``
     - 0.1
     - LR multiplier for sigma (relative to static_phases)
   * - **Cosine Annealing Scheduler**
     -
     -
   * - ``cosine_t0``
     - 1000
     - CosineAnnealingWarmRestarts T_0 parameter
   * - ``cosine_eta_min``
     - 1e-6
     - CosineAnnealingWarmRestarts eta_min parameter
   * - **Loss Function**
     -
     -
   * - ``loss``
     - 'phase_aware'
     - 'mse', 'fidelity', 'hybrid', 'phase_aware'
   * - ``fidelity_weight``
     - 0.5
     - Weight for fidelity term in hybrid/phase_aware loss
   * - ``phase_weight``
     - 0.3
     - Weight for phase loss term in phase_aware loss
   * - **Curriculum Learning**
     -
     -
   * - ``nl_unfreeze_fid``
     - 0.95
     - Fidelity threshold to unfreeze nl_factor
   * - ``sigma_unfreeze_fid``
     - 0.90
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

Training Configuration Examples
-------------------------------

The :class:`TrainingConfig` dataclass supports multiple optimizer and loss function
combinations. Below are two common configurations for different calibration scenarios.

**Example 1: Standard Calibration with Adam + Hybrid Loss**

This configuration balances mean squared error and fidelity objectives, suitable for
general-purpose calibration of synthetic or experimental data.

.. code-block:: python

   from calippo.models import Bell
   from calippo.calibration import (
       TrainingConfig, Trainer, TrainingPipeline, load_data
   )
   import torch

   processor = Bell(
       n_modes=6,
       non_linear=True,
       unbalanced_beam_splitters=True,
       dtype=torch.float64,
   )

   config = TrainingConfig(
       seed=42,
       max_epochs=50000,
       target_fidelity=0.9999,
       check_interval=250,
       xt_check_interval=1000,
       optimizer='adam',
       loss='hybrid',
       fidelity_weight=0.5,
       initial_lr=1e-3,
       max_lr=1.0,
       lr_scheduler_patience=200,
       lr_scheduler_factor=0.5,
       nl_unfreeze_fid=0.99,
       sigma_unfreeze_fid=0.98,
       grad_clip_norm=1.0,
       use_amp=False,
       checkpoint_interval=1000,
       checkpoint_dir='checkpoints/hybrid_adam/',
   )

   train_data, test_data = load_data(
       'data/synthetic_datasets/bell_6modes_random_data.pkl',
       train_ratio=config.train_ratio,
       device='cuda'
   )

   trainer = Trainer(processor, config)
   pipeline = TrainingPipeline(trainer, config)

   success, epochs, best_fid = pipeline.run(
       train_data, test_data,
       data_filepath='data/synthetic_datasets/bell_6modes_random_data.pkl'
   )

   if pipeline.best_weights:
       processor.export_calibration(
           'calibrated_bell_6_hybrid.pkl',
           state_dict=pipeline.best_weights
       )

   pipeline.plot_training_results(save_path='training_hybrid_adam.png')

**Example 2: High-Precision Calibration with Cosine Annealing + Fidelity Loss**

This configuration uses a cosine annealing learning rate schedule with pure fidelity
loss, targeting maximum unitary reconstruction accuracy. Recommended when the
primary metric is test-set fidelity and the data is high-quality.

.. code-block:: python

   from calippo.models import Clements
   from calippo.calibration import (
       TrainingConfig, Trainer, TrainingPipeline, load_data
   )
   import torch

   processor = Clements(
       n_modes=6,
       non_linear=True,
       unbalanced_beam_splitters=True,
       dtype=torch.float64,
   )

   config = TrainingConfig(
       seed=123,
       max_epochs=30000,
       target_fidelity=0.99999,
       check_interval=100,
       xt_check_interval=500,
       optimizer='cosine',
       loss='fidelity',
       initial_lr=5e-3,
       max_lr=1.0,
       lr_scheduler_patience=200,
       lr_scheduler_factor=0.5,
       nl_unfreeze_fid=0.995,
       sigma_unfreeze_fid=0.99,
       grad_clip_norm=0.5,
       use_amp=True,
       checkpoint_interval=500,
       checkpoint_dir='checkpoints/fidelity_cosine/',
   )

   train_data, test_data = load_data(
       'data/synthetic_datasets/clements_6modes_random_data.pkl',
       train_ratio=config.train_ratio,
       device='cuda'
   )

   trainer = Trainer(processor, config)
   pipeline = TrainingPipeline(trainer, config)

   success, epochs, best_fid = pipeline.run(
       train_data, test_data,
       data_filepath='data/synthetic_datasets/clements_6modes_random_data.pkl'
   )

   if pipeline.best_weights:
       processor.export_calibration(
           'calibrated_clements_6_fidelity.pkl',
           state_dict=pipeline.best_weights
       )

   pipeline.plot_training_results(save_path='training_fidelity_cosine.png')

**Optimizer Options**

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Optimizer
     - ``optimizer`` value
     - Description
   * - Adam
     - ``'adam'``
     - Standard Adam with ReduceLROnPlateau scheduling
   * - Adam + L-BFGS
     - ``'adam+lbgs'``
     - Adam warmup followed by L-BFGS refinement (experimental)
   * - Cosine Annealing
     - ``'cosine'``
     - Cosine annealing with warm restarts
   * - OneCycle
     - ``'onecycle'``
     - One-cycle policy with peak LR at ``max_lr``

**Loss Function Options**

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Loss
     - ``loss`` value
     - Description
   * - MSE
     - ``'mse'``
     - Mean squared error on amplitude matrices
   * - Fidelity
     - ``'fidelity'``
     - 1 - fidelity(U_target, U_reconstructed)
   * - Hybrid
     - ``'hybrid'``
     - Weighted combination: ``fidelity_weight * fidelity + (1 - fidelity_weight) * mse``
   * - Phase-Aware
     - ``'phase_aware'``
     - Hybrid + phase cosine loss: ``mse + fidelity_weight*(1-fid) + phase_weight*(1-cos(Δφ))``

Physics-Informed Initialization
-------------------------------

Instead of random initialization, the pipeline uses analytical decomposition on a
reference unitary with **batch-aware correction** for the mean current distribution:

.. code-block:: python

   def _physics_informed_init(self, i_train, u_train, data_filepath):
       # Load theoretical unitary from data file (or use first training sample)
       u_ref = data['u_the'][0:1]  # First sample as batch (1, N, N)
       u_ref, _, _ = make_real_border(u_ref)

       # Decompose to get target phases
       phases_target = model.phases_from_U(u_ref)

       # Batch-aware correction: phases = static_phases + I² @ xtalk_diag
       # We want static_phases ≈ phases_target - mean(I²) @ xtalk_diag
       I2_mean = (i_train**2).mean(dim=0)  # (P,)
       xtalk_diag = 2π / current_2pi² * xtalk_mask.diagonal()
       phase_correction = I2_mean * xtalk_diag

       ideal_xtalk = torch.eye(P) * (2π / current_2pi²) * xtalk_mask
       model.static_phases.copy_(phases_target - phase_correction)
       model.xtalk.copy_(ideal_xtalk)

This provides a physically meaningful starting point close to the solution basin,
achieving >80% initial fidelity on training data.

LR Finder
---------

.. autofunction:: calippo.calibration.lr_finder

The LR finder performs a classic learning rate range test optimized for CPU/float64:

1. Saves model/optimizer state
2. Ramps LR exponentially from ``init_lr`` (1e-7) to ``max_lr`` (0.1) over ``steps`` (50)
3. Records loss at each step
4. Finds steepest descent point *before* loss divergence (noise onset)
5. Restores original state and returns optimal LR (floored at 1e-3)

.. code-block:: python

   opt_lr = lr_finder(
       model=processor,
       optimizer=optimizer,
       criterion=criterion,
       i_train=currents_train,
       u_target_train=u_exp_train,
       init_lr=1e-7,
       max_lr=0.1,
       steps=50,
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
     - ``nl_unfreeze_fid`` (0.95)
     - Frozen at 0 until fidelity > threshold, then unfrozen
   * - ``sigma``
     - ``sigma_unfreeze_fid`` (0.90)
     - Frozen at π/4 until fidelity > threshold, then unfrozen

Lower thresholds allow non-linear parameters to be learned earlier in training.
This prevents early optimization from corrupting sensitive non-linear parameters.

Crosstalk Manager
-----------------

.. autoclass:: calippo.calibration.CrosstalkManager
   :members:
   :undoc-members:
   :show-inheritance:

The :class:`CrosstalkManager` detects and corrects anomalous cross-talk coefficients
using **mesh-aware per-column statistics** with hysteresis and **soft correction**:

**Detection Thresholds:**

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Threshold
     - Default
     - Description
   * - ``DIAG_TOLERANCE``
     - 2.00
     - Max diagonal deviation from column median (200%)
   * - ``OFFDIAG_LIMIT``
     - 2.00
     - Max off-diagonal as fraction of column median (200%)
   * - ``OFFDIAG_RESET``
     - 0.10
     - Target value for offending off-diagonals (10% of median)
   * - ``MIN_VIOLATIONS``
     - 3
     - Consecutive violations before correction (hysteresis)
   * - ``ABS_DIAG_MIN``
     - 1e-4
     - Absolute minimum for diagonal entries
   * - ``ABS_OFFDIAG_MAX``
     - 1.0
     - Absolute maximum for off-diagonal entries
   * - ``BLEND_FACTOR``
     - 0.3
     - Soft correction blending factor per step (30% toward target)

**Repair Process:**

1. Analyze per-column median of diagonal entries (mesh-aware: Bell is column-wise)
2. Flag diagonals deviating >200% from column median or <1e-4
3. Flag off-diagonals >200% of column median or >1.0 absolute
4. Track violations across epochs (hysteresis)
5. **Soft correct** confirmed anomalies: blend toward target (off-diagonals → 10% of median, diagonals → median)
6. Re-randomize corresponding static phases only on first correction (hard reset)
7. Optionally restart optimizer with LR finder's optimal LR (only on escape)

This eliminates the loss spikes caused by hard resets in the previous implementation.

Trainer
-------

.. autoclass:: calippo.calibration.Trainer
   :members:
   :undoc-members:
   :show-inheritance:

The :class:`Trainer` handles single-epoch training with:

* **Differential learning rates** per parameter group:
  - static_phases: 1.0x base LR
  - xtalk: 0.5x base LR
  - nl_factor: 0.1x base LR
  - sigma: 0.1x base LR
* Fused Adam optimizer (CUDA)
* **CosineAnnealingWarmRestarts** scheduler (T_0=1000, T_mult=2, eta_min=1e-6)
* Optional AMP (float32 forward, float64 accumulation)
* Gradient clipping (default 1.0)
* **Phase-aware loss** option combining MSE, fidelity, and phase cosine loss
* Soft constraints via parameterization (no post-step constraint enforcement)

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
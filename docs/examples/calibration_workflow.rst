Calibration Workflow Examples
=============================

Complete examples for the calibration training pipeline.

Synthetic Data Calibration
--------------------------

.. code-block:: python

   import torch
   import pathlib
   from calippo.models import Bell
   from calippo.calibration import (
       TrainingConfig, Trainer, TrainingPipeline, load_data
   )
   from calippo.simulation import generate_random_calibration, generate_random_currents
   from calippo.tools import amplitude_fidelity

   # ============================================================
   # 1. Generate synthetic ground-truth calibration & dataset
   # ============================================================

   n_modes = 6
   num_samples = 3000
   xtalk_ampl = 0.06
   decay_factor = 0.2
   noise = 0.05
   current_ampl = torch.sqrt(2 * torch.pi / xtalk_ampl)

   # Ground truth processor
   gt_processor = Bell(
       n_modes=n_modes,
       non_linear=True,
       unbalanced_beam_splitters=True,
       dtype=torch.float64,
   )

   # Generate random calibration
   sp, xt, nl, sigma = generate_random_calibration(
       gt_processor,
       xtalk_ampl=xtalk_ampl,
       decay_factor=decay_factor,
       static_phases_ampl=2 * torch.pi,
       noise=noise,
   )

   # Export and load into ground truth
   gt_processor.export_calibration(
       'gt_calibration.pkl',
       state_dict={'static_phases': sp, 'xtalk': xt, 'nl_factor': nl, 'sigma': sigma}
   )
   gt_processor.load_calibration('gt_calibration.pkl')

   # Ideal reference processor (diagonal crosstalk only)
   ideal_processor = Bell(
       n_modes=n_modes,
       non_linear=True,
       unbalanced_beam_splitters=True,
       dtype=torch.float64,
   )
   with torch.no_grad():
       ideal_processor.xtalk.mul_(xtalk_ampl)

   # Generate dataset
   currents = generate_random_currents(gt_processor, current_ampl, batch_size=num_samples)

   with torch.no_grad():
       phases_ideal = ideal_processor.phases_from_currents(currents)
       u_the = ideal_processor.U_from_phases(phases_ideal)
       u_exp = gt_processor(currents) ** 2  # Power matrices

   # Save dataset
   dataset = {
       'u_the': u_the.cpu(),
       'u_exp': u_exp.cpu(),
       'currents': currents.cpu(),
   }
   import pickle
   with open('synthetic_dataset.pkl', 'wb') as f:
       pickle.dump(dataset, f)

   print(f"Dataset generated: {num_samples} samples")
   print(f"Baseline fidelity: {amplitude_fidelity(u_the.abs(), torch.sqrt(u_exp)).mean():.4f}")

   # ============================================================
   # 2. Train digital twin on synthetic data
   # ============================================================

   # Model to calibrate (starts from ideal initialization)
   model = Bell(
       n_modes=n_modes,
       non_linear=True,
       unbalanced_beam_splitters=True,
       dtype=torch.float64,
   )

   # Training configuration
   config = TrainingConfig(
       seed=42,
       max_epochs=20000,
       target_fidelity=0.999,
       check_interval=100,
       xt_check_interval=2000,
       escape_patience=500,
       max_escape_attempts=10,
       optimizer='adam',
       loss='phase_aware',
       fidelity_weight=0.5,
       phase_weight=0.3,
       nl_unfreeze_fid=0.95,
       sigma_unfreeze_fid=0.90,
       checkpoint_interval=1000,
       checkpoint_dir='checkpoints_synthetic/',
       grad_clip_norm=1.0,
       use_amp=False,
   )

   # Load data
   train_data, test_data = load_data(
       'synthetic_dataset.pkl',
       train_ratio=config.train_ratio,
       device='cuda' if torch.cuda.is_available() else 'cpu',
   )

   # Train
   trainer = Trainer(model, config)
   pipeline = TrainingPipeline(trainer, config)

   success, epochs, best_fid = pipeline.run(
       train_data, test_data,
       data_filepath='synthetic_dataset.pkl'
   )

   print(f"Training {'succeeded' if success else 'completed'}: "
         f"epochs={epochs}, best_fidelity={best_fid:.6f}")

   # Export best calibration
   if pipeline.best_weights:
       model.export_calibration(
           'calibrated_bell_6.pkl',
           state_dict=pipeline.best_weights
       )

   # Plot results
   pipeline.plot_training_results(
       save_path='training_results_synthetic.png',
       show=True
   )

Experimental Data Calibration
-----------------------------

.. code-block:: python

   import torch
   from calippo.models import Bell
   from calippo.calibration import (
       TrainingConfig, Trainer, TrainingPipeline, load_data
   )

   # Model
   model = Bell(
       n_modes=6,
       non_linear=True,
       unbalanced_beam_splitters=True,
       dtype=torch.float64,
   )

   # Configuration (adjusted for experimental data)
   config = TrainingConfig(
       seed=42,
       max_epochs=50000,
       target_fidelity=0.9999,
       check_interval=250,
       xt_check_interval=2000,
       escape_patience=500,
       max_escape_attempts=10,
       optimizer='adam',
       loss='phase_aware',
       fidelity_weight=0.5,
       phase_weight=0.3,
       nl_unfreeze_fid=0.95,
       sigma_unfreeze_fid=0.90,
       checkpoint_interval=1000,
       checkpoint_dir='checkpoints_experimental/',
       grad_clip_norm=1.0,
       use_amp=torch.cuda.is_available(),
   )

   # Load experimental data
   train_data, test_data = load_data(
       'data/experimental_data.pkl',
       train_ratio=config.train_ratio,
       device='cuda' if torch.cuda.is_available() else 'cpu',
   )

   # Train
   trainer = Trainer(model, config)
   pipeline = TrainingPipeline(trainer, config)

   success, epochs, best_fid = pipeline.run(
       train_data, test_data,
       data_filepath='data/experimental_data.pkl'
   )

   # Export
   if pipeline.best_weights:
       model.export_calibration(
           'bell_6_experimental_calibrated.pkl',
           state_dict=pipeline.best_weights
       )

   pipeline.plot_training_results(
       save_path='training_results_experimental.png',
       show=True
   )

Resuming from Checkpoint
------------------------

.. code-block:: python

   import torch
   from calippo.models import Bell
   from calippo.calibration import (
       TrainingConfig, Trainer, TrainingPipeline, load_data
   )

   model = Bell(n_modes=6, non_linear=True, unbalanced_beam_splitters=True)
   config = TrainingConfig(max_epochs=50000, checkpoint_dir='checkpoints/')

   train_data, test_data = load_data('data/dataset.pkl', device='cuda')

   trainer = Trainer(model, config)
   pipeline = TrainingPipeline(trainer, config)

   # Resume from checkpoint
   success, epochs, best_fid = pipeline.run(
       train_data, test_data,
       resume_from='checkpoints/checkpoint_epoch_10000.pkl',
       data_filepath='data/dataset.pkl'
   )

Custom Loss Function
--------------------

.. code-block:: python

   import torch
   from calippo.calibration import Trainer, TrainingConfig

   class CustomTrainer(Trainer):
       def __init__(self, model, config):
           super().__init__(model, config)
           # Override criterion
           self.criterion = self.custom_loss

       def custom_loss(self, pred, target):
           # pred: (B, N, N) predicted amplitudes
           # target: (B, N, N) target amplitudes
           mse = torch.nn.functional.mse_loss(pred, target)

           # Add fidelity term
           fid = 1.0 - amplitude_fidelity(target, pred).mean()

           # Add L2 regularization on xtalk
           xtalk_reg = 1e-4 * (self.model.xtalk ** 2).mean()

           return mse + 0.5 * fid + xtalk_reg

   # Use custom trainer
   trainer = CustomTrainer(model, config)

Evaluating Calibrated Model
---------------------------

.. code-block:: python

   import torch
   from calippo.models import Bell
   from calippo.calibration import load_data
   from calippo.tools import fidelity, amplitude_fidelity, make_real_border

   # Load calibrated model
   model = Bell(
       n_modes=6,
       calibration_file='calibrated_bell_6.pkl',
       non_linear=True,
       unbalanced_beam_splitters=True,
   )

   # Load test data
   _, test_data = load_data('synthetic_dataset.pkl', train_ratio=0.8, device='cuda')
   currents_test, u_exp_test = test_data

   # Evaluate
   model.eval()
   with torch.no_grad():
       u_pred = model(currents_test)  # |U|^2
       u_pred_amp = torch.sqrt(u_pred)

       # Need theoretical unitaries for full fidelity
       # Load from dataset
       import pickle
       with open('synthetic_dataset.pkl', 'rb') as f:
           data = pickle.load(f)
       u_the_test = data['u_the'][int(0.8 * len(data['currents'])):].to('cuda')
       u_the_test, _, _ = make_real_border(u_the_test)

       fid = fidelity(u_the_test, u_pred_amp).mean()
       fid_amp = amplitude_fidelity(u_the_test.abs(), u_pred_amp).mean()

       print(f"Test fidelity: {fid:.6f}")
       print(f"Test amplitude fidelity: {fid_amp:.6f}")

       # Per-sample statistics
       fids = fidelity(u_the_test, u_pred_amp)
       print(f"Fidelity stats: min={fids.min():.6f}, "
             f"max={fids.max():.6f}, std={fids.std():.6f}")

Analyzing Cross-Talk Matrix
---------------------------

.. code-block:: python

   import torch
   import matplotlib.pyplot as plt
   import numpy as np
   from calippo.models import Bell

   model = Bell(n_modes=6, calibration_file='calibrated_bell_6.pkl')

   # Visualize cross-talk
   xtalk = model.xtalk.detach().cpu().numpy()

   fig, axes = plt.subplots(1, 3, figsize=(15, 4))

   # Full matrix
   im0 = axes[0].imshow(xtalk, cmap='RdBu_r', aspect='auto')
   axes[0].set_title('Full Cross-Talk Matrix')
   axes[0].set_xlabel('Aggressor')
   axes[0].set_ylabel('Victim')
   plt.colorbar(im0, ax=axes[0], label='rad/mA²')

   # Diagonal
   axes[1].plot(np.diag(xtalk), 'o-')
   axes[1].set_title('Diagonal (Self-Heating)')
   axes[1].set_xlabel('Phase Shifter Index')
   axes[1].set_ylabel('rad/mA²')
   axes[1].grid(True)

   # Off-diagonal statistics
   off_diag = xtalk[~np.eye(xtalk.shape[0], dtype=bool)]
   axes[2].hist(off_diag, bins=50, edgecolor='black', alpha=0.7)
   axes[2].set_title('Off-Diagonal Distribution')
   axes[2].set_xlabel('rad/mA²')
   axes[2].set_ylabel('Count')
   axes[2].grid(True)

   plt.tight_layout()
   plt.savefig('xtalk_analysis.png', dpi=150)
   plt.show()

   # Print statistics
   print(f"Diagonal: mean={np.diag(xtalk).mean():.4f}, std={np.diag(xtalk).std():.4f}")
   print(f"Off-diagonal: mean={off_diag.mean():.4f}, std={off_diag.std():.4f}")
   print(f"Max off-diagonal: {off_diag.max():.4f}")
   print(f"Sparsity: {(np.abs(xtalk) < 1e-6).mean()*100:.1f}%")
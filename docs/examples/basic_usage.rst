Basic Usage Examples
====================

This page contains complete, runnable examples for common tasks.

Creating and Using a Processor
------------------------------

.. code-block:: python

   import torch
   from calippo.models import Bell, Clements
   from calippo.tools import get_haar_unitary, fidelity, make_real_border

   # Create a Bell processor (6 modes)
   processor = Bell(
       n_modes=6,
       non_linear=True,
       unbalanced_beam_splitters=True,
       dtype=torch.float64,
   )

   print(f"Modes: {processor.n_modes}")
   print(f"Phase shifters: {processor.n_phases}")
   print(f"Device: {processor.device}")
   print(f"Dtype: {processor.dtype}")

   # Generate a random target unitary
   U_target = get_haar_unitary(6, batch_size=1)
   U_target, _, _ = make_real_border(U_target)

   # Decompose to phases
   phases = processor.phases_from_U(U_target)
   print(f"Phases shape: {phases.shape}")  # (30,)

   # Convert to currents (compensates cross-talk & non-linearity)
   currents = processor.currents_from_phases(phases)
   print(f"Currents shape: {currents.shape}")  # (30,)
   print(f"Current range: {currents.min():.3f} - {currents.max():.3f} mA")

   # Forward propagation
   U_reconstructed = processor(currents)
   print(f"Reconstructed shape: {U_reconstructed.shape}")  # (6, 6)

   # Check fidelity
   fid = fidelity(U_target, U_reconstructed)
   print(f"Fidelity: {fid.item():.6f}")

   # Amplitude fidelity (phase-insensitive)
   from calippo.tools import amplitude_fidelity
   fid_amp = amplitude_fidelity(U_target, U_reconstructed)
   print(f"Amplitude fidelity: {fid_amp.item():.6f}")

Batch Processing
----------------

.. code-block:: python

   import torch
   from calippo.models import Bell
   from calippo.tools import get_haar_unitary, make_real_border, fidelity

   processor = Bell(n_modes=6, non_linear=True, unbalanced_beam_splitters=True)

   # Batch of 100 random unitaries
   batch_size = 100
   U_batch = get_haar_unitary(6, batch_size=batch_size)
   U_batch, _, _ = make_real_border(U_batch)

   # Decompose all at once
   phases_batch = processor.phases_from_U(U_batch)  # (100, 30)

   # Convert to currents
   currents_batch = processor.currents_from_phases(phases_batch)  # (100, 30)

   # Forward propagation (batched)
   U_reconstructed_batch = processor(currents_batch)  # (100, 6, 6)

   # Compute fidelities
   fids = fidelity(U_batch, U_reconstructed_batch)  # (100,)
   print(f"Mean fidelity: {fids.mean():.6f}")
   print(f"Min fidelity: {fids.min():.6f}")
   print(f"Max fidelity: {fids.max():.6f}")

Loading and Saving Calibration
------------------------------

.. code-block:: python

   import torch
   from calippo.models import Bell
   from calippo.tools import get_haar_unitary, fidelity, make_real_border

   # Create processor with calibration file
   processor = Bell(
       n_modes=6,
       calibration_file='calibrations/bell_6_calibrated.pkl',
       non_linear=True,
       unbalanced_beam_splitters=True,
   )

   # Or load into existing processor
   processor2 = Bell(n_modes=6, non_linear=True, unbalanced_beam_splitters=True)
   processor2.load_calibration('calibrations/bell_6_calibrated.pkl')

   # Export calibration (e.g., after training)
   processor.export_calibration('my_calibration.pkl')

   # Export specific weights (e.g., best checkpoint)
   processor.export_calibration(
       'best_calibration.pkl',
       state_dict=best_checkpoint_weights
   )

Working with Phases and Currents Directly
-----------------------------------------

.. code-block:: python

   import torch
   from calippo.models import Bell

   processor = Bell(n_modes=6)

   # Random currents
   currents = torch.rand(processor.n_phases) * 10.0  # 0-10 mA

   # Currents -> Phases
   phases = processor.phases_from_currents(currents)
   print(f"Phases: {phases}")

   # Phases -> Unitary amplitudes
   U_mag = processor.U_from_phases(phases)
   print(f"|U| shape: {U_mag.shape}")

   # Phases -> Currents (inverse)
   currents_back = processor.currents_from_phases(phases)
   print(f"Round-trip error: {(currents - currents_back).abs().max():.2e}")

   # Batched
   batch_currents = torch.rand(50, processor.n_phases) * 10.0
   batch_phases = processor.phases_from_currents(batch_currents)  # (50, 30)
   batch_U = processor.U_from_phases(batch_phases)  # (50, 6, 6)

Using Different Precisions
--------------------------

.. code-block:: python

   import torch
   from calippo.models import Bell
   from calippo.tools import get_haar_unitary, fidelity, make_real_border

   # Float64 (default, higher precision)
   processor64 = Bell(n_modes=6, dtype=torch.float64)

   # Float32 (faster, less memory)
   processor32 = Bell(n_modes=6, dtype=torch.float32)

   U_target = get_haar_unitary(6, batch_size=10, dtype=torch.float32)
   U_target, _, _ = make_real_border(U_target)

   # Both work identically
   phases64 = processor64.phases_from_U(U_target.to(torch.complex128))
   phases32 = processor32.phases_from_U(U_target)

   currents64 = processor64.currents_from_phases(phases64)
   currents32 = processor32.currents_from_phases(phases32)

   print(f"Float64 currents: {currents64.dtype}")
   print(f"Float32 currents: {currents32.dtype}")

Device Management
-----------------

.. code-block:: python

   import torch
   from calippo.models import Bell
   from calippo.tools import get_device

   # Automatic device selection
   processor = Bell(n_modes=6)  # Uses CUDA if available
   print(f"Auto device: {processor.device}")

   # Explicit device
   processor_cpu = Bell(n_modes=6, device='cpu')
   processor_gpu = Bell(n_modes=6, device='cuda:0')

   # Move existing model
   processor.to('cuda:1')

   # Check device
   assert processor.static_phases.device == processor.device
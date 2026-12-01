Tools
=====

The :mod:`calippo.tools` module provides utility functions for data processing,
metrics, and synthetic data generation.

Module Overview
---------------

.. automodule:: calippo.tools
   :members:
   :undoc-members:
   :show-inheritance:

Device Management
-----------------

.. autofunction:: calippo.tools.get_device

Selects the compute device with CUDA fallback:

.. code-block:: python

   from calippo.tools import get_device

   device = get_device()           # 'cuda' if available, else 'cpu'
   device = get_device('cpu')      # Force CPU
   device = get_device('cuda:1')   # Specific GPU

Matrix Normalization
--------------------

.. autofunction:: calippo.tools.sinkhorn

Sinkhorn–Knopp algorithm for doubly-stochastic normalization:

.. math::

   U_{norm} = D_{out} \cdot U \cdot D_{in}

where rows and columns of :math:`U_{norm}` sum to 1.

.. code-block:: python

   from calippo.tools import sinkhorn

   # Input must be batched: (B, N, N)
   U_power = torch.abs(U_noisy) ** 2
   U_norm, D_in, D_out = sinkhorn(U_power, tol=1e-6, max_iter=1000)

   # Reconstruct normalized complex matrix
   U_restored = torch.sqrt(U_norm) * torch.exp(1j * torch.angle(U_noisy))

**Parameters:**

* ``U`` — (B, N, N) positive tensor batch
* ``tol`` — Convergence tolerance (default 1e-6)
* ``max_iter`` — Maximum iterations (default 1000)

**Returns:**

* ``U_norm`` — Normalized doubly-stochastic matrix batch (B, N, N)
* ``D_in`` — Right diagonal scaling factors (B, N)
* ``D_out`` — Left diagonal scaling factors (B, N)

Fidelity Metrics
----------------

.. autofunction:: calippo.tools.fidelity

Standard unitary fidelity:

.. math::

   F = \frac{|\mathrm{Tr}(U_{target}^\dagger U_{exp})|}{N}

.. code-block:: python

   from calippo.tools import fidelity

   fid = fidelity(U_target, U_exp)  # Scalar or (B,) tensor
   print(f"Mean fidelity: {fid.mean():.6f}")

.. autofunction:: calippo.tools.amplitude_fidelity

Amplitude-only fidelity (ignores phase):

.. math::

   F_{amp} = \frac{|\mathrm{Tr}(|U_{target}|^\dagger |U_{exp}|)|}{N}

.. code-block:: python

   from calippo.tools import amplitude_fidelity

   fid_amp = amplitude_fidelity(U_target, U_exp)

Real Border Transformation
--------------------------

.. autofunction:: calippo.tools.make_real_border

Makes a unitary "real-bordered" by applying diagonal phase corrections:

.. math::

   R = D_{left} \cdot U \cdot D_{right}

such that the first row and column of :math:`R` are entirely real.

.. code-block:: python

   from calippo.tools import make_real_border

   # Input must be batched: (B, N, N)
   R, D_left, D_right = make_real_border(U)
   # U = D_left @ R @ D_right

**Use case:** Required before Clements decomposition to fix global phase ambiguity.

**Parameters:**

* ``U`` — (B, N, N) unitary tensor batch

**Returns:**

* ``R`` — Real-bordered unitary batch (B, N, N)
* ``D_left`` — Left diagonal unitary corrections (B, N, N)
* ``D_right`` — Right diagonal unitary corrections (B, N, N)

Random Unitary Generation
-------------------------

.. autofunction:: calippo.tools.get_haar_unitary

Generates Haar-distributed random unitaries via QR decomposition:

.. code-block:: python

   from calippo.tools import get_haar_unitary

   # Single unitary (returns shape (1, 6, 6))
   U = get_haar_unitary(6)  # (1, 6, 6)

   # Batch
   U_batch = get_haar_unitary(6, batch_size=100)  # (100, 6, 6)

   # With seed for reproducibility
   U = get_haar_unitary(6, seed=42)

   # On specific device/dtype
   U = get_haar_unitary(6, device='cuda', dtype=torch.float32)

**Algorithm:** Complex Ginibre matrix :math:`X \sim \mathcal{CN}(0, 1/2)`, QR decomposition,
column phase fixing via :math:`\mathrm{diag}(R)`.

Synthetic Data Generation
-------------------------

The :mod:`calippo.simulation` module provides utilities for generating synthetic
calibrations and datasets.

.. automodule:: calippo.simulation
   :members:
   :undoc-members:
   :show-inheritance:

Random Calibration
^^^^^^^^^^^^^^^^^^

.. autofunction:: calippo.simulation.generate_random_calibration

Generates physically plausible calibration parameters:

.. code-block:: python

   from calippo.simulation import generate_random_calibration
   from calippo.models import Bell

   processor = Bell(n_modes=6, non_linear=True, unbalanced_beam_splitters=True)

   sp, xt, nl, sigma = generate_random_calibration(
       model=processor,
       xtalk_ampl=0.06,        # Self-heating gain (rad/mA²)
       decay_factor=0.2,       # Thermal decay per waveguide
       static_phases_ampl=2*torch.pi,
       noise=0.05,             # Relative noise on xtalk
   )

   # Export to file
   processor.export_calibration('random_cal.pkl', state_dict={
       'static_phases': sp,
       'xtalk': xt,
       'nl_factor': nl,
       'sigma': sigma,
   })

**Physics Model:**

1. Per-column thermal decay: :math:`g(r, m_a) = A \cdot d^{|r - m_a|}`
2. Differential MZI contributions on edge columns
3. Relative noise on non-zero cross-talk entries
4. Non-linear factor scaled to noise level

Random Currents
^^^^^^^^^^^^^^^

.. autofunction:: calippo.simulation.generate_random_currents

.. code-block:: python

   from calippo.simulation import generate_random_currents

   # Single vector
   I = generate_random_currents(processor, current_ampl=10.0)

   # Batch
   I_batch = generate_random_currents(processor, current_ampl=10.0, batch_size=1000)

**Distribution:** Square-root of uniform for uniform phase coverage.

Complete Synthetic Dataset Generation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from calippo.simulation import generate_random_calibration, generate_random_currents
   from calippo.models import Bell
   from calippo.tools import amplitude_fidelity
   import torch, pickle, pathlib

   n_modes = 6
   num_samples = 3000
   xtalk_ampl = 0.06
   decay_factor = 0.2
   noise = 0.05
   current_ampl = torch.sqrt(2 * torch.pi / xtalk_ampl)

   # Ground truth processor
   gt = Bell(n_modes=n_modes, non_linear=True, unbalanced_beam_splitters=True)
   ideal = Bell(n_modes=n_modes, non_linear=True, unbalanced_beam_splitters=True)
   with torch.no_grad():
       ideal.xtalk.mul_(xtalk_ampl)  # Ideal diagonal crosstalk

   # Generate calibration
   sp, xt, nl, sigma = generate_random_calibration(gt, xtalk_ampl, decay_factor, noise=noise)
   gt.export_calibration('gt_cal.pkl', state_dict={
       'static_phases': sp, 'xtalk': xt, 'nl_factor': nl, 'sigma': sigma
   })
   gt.load_calibration('gt_cal.pkl')

   # Generate data
   currents = generate_random_currents(gt, current_ampl, batch_size=num_samples)
   with torch.no_grad():
       phases_ideal = ideal.phases_from_currents(currents)
       u_the = ideal.U_from_phases(phases_ideal)
       u_exp = gt(currents) ** 2  # Power matrices

   # Save dataset
   dataset = {'u_the': u_the.cpu(), 'u_exp': u_exp.cpu(), 'currents': currents.cpu()}
   with open('synthetic_data.pkl', 'wb') as f:
       pickle.dump(dataset, f)

   print(f"Baseline fidelity: {amplitude_fidelity(u_the.abs(), torch.sqrt(u_exp)).mean():.4f}")

Common Workflows
----------------

Preprocessing Experimental Data
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from calippo.tools import sinkhorn, make_real_border, amplitude_fidelity
   from calippo.calibration import load_data

   # Load raw data
   train_data, test_data = load_data('experimental_data.pkl')

   # train_data = (currents_train, u_exp_train) where u_exp_train is |U| amplitudes
   # The load_data function already applies:
   #   u_the -> make_real_border
   #   u_exp -> sqrt(sinkhorn(u_exp))

Evaluating Model Quality
^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from calippo.tools import fidelity, amplitude_fidelity, make_real_border

   # After training, evaluate on test set
   model.eval()
   with torch.no_grad():
       u_pred = model(currents_test)  # |U|^2 amplitudes
       u_pred_sqrt = torch.sqrt(u_pred)

       # Compare with ground truth unitaries
       u_true = u_the_test  # From dataset
       u_true, _, _ = make_real_border(u_true)

       fid = fidelity(u_true, u_pred_sqrt).mean()
       fid_amp = amplitude_fidelity(u_true.abs(), u_pred_sqrt).mean()

       print(f"Fidelity: {fid:.6f}, Amplitude Fidelity: {fid_amp:.6f}")

Visualizing Cross-Talk Matrix
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   import matplotlib.pyplot as plt

   xtalk = processor.xtalk.detach().cpu().numpy()
   plt.figure(figsize=(8, 6))
   plt.imshow(xtalk, cmap='RdBu_r', aspect='auto')
   plt.colorbar(label='Cross-talk (rad/mA²)')
   plt.title('Thermal Cross-Talk Matrix')
   plt.xlabel('Aggressor')
   plt.ylabel('Victim')
   plt.show()
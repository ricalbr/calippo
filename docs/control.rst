Hardware Control
================

The :mod:`calippo.control` module provides a high-level interface for characterizing
physical Universal Photonic Processors using laboratory equipment.

Requirements
------------

Hardware control requires the `fastruments` package and compatible instruments:

* **Lfiber Switch** — Fiber optic switch for input routing
* **Santec OPM150** — Optical power meter for output measurement
* **Qontrol Q8iv** — Current/voltage driver for phase shifters

.. code-block:: bash

   pip install fastruments

UniversalPhotonicProcessor
--------------------------

.. autoclass:: calippo.control.UniversalPhotonicProcessor
   :members:
   :undoc-members:
   :show-inheritance:

The :class:`UniversalPhotonicProcessor` class integrates all hardware and provides
a unified interface for UPP characterization.

Initialization
^^^^^^^^^^^^^^

.. code-block:: python

   from calippo.control import UniversalPhotonicProcessor

   upp = UniversalPhotonicProcessor(
       num_modes=6,
       mesh_type='bell',           # 'bell' or 'clements'
       wavelength_nm=1550,         # Operation wavelength
       imax=20.0,                  # Current compliance (mA)
       vmax=5.0,                   # Voltage compliance (V)
       switch_resource='USB0::0x1313::0x804A::M00000001::INSTR',
       q8iv_resource='/dev/ttyUSB0',
       switch_channels=[1, 2, 3, 4, 5, 6],      # Optional: input fiber ports
       opm_channels=[1, 2, 3, 4, 5, 6],         # Optional: output OPM ports
       shifter_channels=list(range(30)),        # Optional: Q8iv channels (0-29 for N=6)
       switch_transient=0.5,      # Switch settling time (s)
       UPP_transient=0.5,         # UPP reconfiguration time (s)
       verbose=True,
   )

**Parameters:**

* ``num_modes`` — Number of optical modes N
* ``mesh_type`` — Architecture ('bell' or 'clements'), selects digital twin
* ``wavelength_nm`` — Wavelength for OPM measurement
* ``imax`` / ``vmax`` — Q8iv compliance limits
* ``switch_resource`` — VISA resource string for Lfiber switch (optional)
* ``q8iv_resource`` — Serial port for Qontrol Q8iv (optional)
* ``switch_channels`` — Physical switch ports for inputs (default 1..N)
* ``opm_channels`` — Physical OPM ports for outputs (default 1..N)
* ``shifter_channels`` — Q8iv channels for phase shifters (default 0..P-1)

All hardware parameters are optional — the digital twin initializes without hardware.

Digital Twin Access
^^^^^^^^^^^^^^^^^^^

The digital twin is accessible via ``upp.dtwin``:

.. code-block:: python

   # Access the underlying mesh model
   processor = upp.dtwin  # Bell or Clements instance

   # Use all Mesh methods
   phases = processor.phases_from_U(U_target)
   currents = processor.currents_from_phases(phases)
   U_mag = processor(currents)

Optical Measurements
--------------------

Power Matrix Measurement
^^^^^^^^^^^^^^^^^^^^^^^^

.. automethod:: calippo.control.UniversalPhotonicProcessor.measure_power_matrix

Measures the raw N×N optical power transmission matrix:

.. code-block:: python

   power_matrix = upp.measure_power_matrix()
   # Returns: np.ndarray (N, N) in Watts
   # Element [j, i] = power from input i to output j

**Procedure:**

1. For each input channel i:
   a. Switch to input i
   b. Wait ``switch_transient``
   c. Read all output powers from OPM
2. Returns power matrix with negative values clamped to 0

Unitary Matrix Measurement
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automethod:: calippo.control.UniversalPhotonicProcessor.measure_unitary_matrix

Measures and reconstructs the unitary amplitude matrix:

.. code-block:: python

   unitary = upp.measure_unitary_matrix()
   # Returns: np.ndarray (N, N) of :math:`|U_ij|` amplitudes

**Procedure:**
1. Measure power matrix
2. Apply Sinkhorn normalization to make doubly-stochastic
3. Return square root (amplitudes)

**Note:** Phase information is not recovered — only amplitudes :math:`|U_ij|`.

Electrical Characterization
---------------------------

Shifter Resistance Measurement
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automethod:: calippo.control.UniversalPhotonicProcessor.measure_shifter_resistances

Measures DC resistance of all phase shifters:

.. code-block:: python

   resistances = upp.measure_shifter_resistances(test_current=2.0)
   # Returns: np.ndarray (P,) in Ohms

**Procedure:**
1. Apply ``test_current`` to all shifters simultaneously
2. Measure voltage on each channel
3. Compute R = V/I for each shifter
4. Set all currents to zero

Current Control
---------------

Apply Currents
^^^^^^^^^^^^^^

.. automethod:: calippo.control.UniversalPhotonicProcessor.set_shifter_currents

.. code-block:: python

   import numpy as np

   # From digital twin
   currents = processor.currents_from_phases(phases).cpu().numpy()

   # Apply to hardware
   upp.set_shifter_currents(currents)

Zero All Currents
^^^^^^^^^^^^^^^^^

.. automethod:: calippo.control.UniversalPhotonicProcessor.set_all_zero

.. code-block:: python

   upp.set_all_zero()

Resource Management
-------------------

.. automethod:: calippo.control.UniversalPhotonicProcessor.close

Always close hardware connections:

.. code-block:: python

   try:
       # Measurements
       power = upp.measure_power_matrix()
       unitary = upp.measure_unitary_matrix()
   finally:
       upp.close()

Or use as context manager (if implemented):

.. code-block:: python

   with UniversalPhotonicProcessor(...) as upp:
       unitary = upp.measure_unitary_matrix()

Complete Characterization Workflow
----------------------------------

.. code-block:: python

   from calippo.control import UniversalPhotonicProcessor
   from calippo.tools import get_haar_unitary, make_real_border, fidelity
   import numpy as np

   # Initialize
   upp = UniversalPhotonicProcessor(
       num_modes=6,
       mesh_type='bell',
       wavelength_nm=1550,
       imax=20.0,
       vmax=5.0,
       switch_resource='USB0::0x1313::0x804A::M00000001::INSTR',
       q8iv_resource='/dev/ttyUSB0',
   )

   try:
       # 1. Measure shifter resistances
       print("Measuring resistances...")
       R = upp.measure_shifter_resistances(test_current=2.0)
       print(f"Resistances: {R.mean():.1f} ± {R.std():.1f} Ω")

       # 2. Measure baseline unitary (zero currents)
       print("Measuring baseline unitary...")
       U_zero = upp.measure_unitary_matrix()

       # 3. Test random unitaries
       print("Testing random unitaries...")
       fidelities = []
       for _ in range(10):
           U_target = get_haar_unitary(6, batch_size=1)
           U_target, _, _ = make_real_border(U_target)

           phases = upp.dtwin.phases_from_U(U_target)
           currents = upp.dtwin.currents_from_phases(phases).cpu().numpy()

           upp.set_shifter_currents(currents)
           U_meas = upp.measure_unitary_matrix()

           fid = fidelity(U_target.squeeze(0), torch.from_numpy(U_meas)).item()
           fidelities.append(fid)
           print(f"  Fidelity: {fid:.6f}")

       print(f"Mean fidelity: {np.mean(fidelities):.6f}")

       # 4. Zero currents
       upp.set_all_zero()

   finally:
       upp.close()

Calibration Data Acquisition
----------------------------

For building calibration datasets, measure (currents, power_matrix) pairs:

.. code-block:: python

   import pickle
   import numpy as np
   from calippo.control import UniversalPhotonicProcessor
   from calippo.tools import get_haar_unitary, make_real_border, sinkhorn

   upp = UniversalPhotonicProcessor(
       num_modes=6, mesh_type='bell', wavelength_nm=1550,
       imax=20.0, vmax=5.0,
       switch_resource=..., q8iv_resource=...
   )

   num_samples = 3000
   current_ampl = 10.0  # mA
   P = 6 * 5  # 30 phase shifters

   currents_list = []
   u_exp_list = []
   u_the_list = []

   try:
       for i in range(num_samples):
           # Random target unitary
           U_target = get_haar_unitary(6, batch_size=1)
           U_target, _, _ = make_real_border(U_target)

           # Decompose and convert to currents
           phases = upp.dtwin.phases_from_U(U_target)
           currents = upp.dtwin.currents_from_phases(phases).cpu().numpy().squeeze()

           # Apply and measure
           upp.set_shifter_currents(currents)
           power_matrix = upp.measure_power_matrix()

           # Normalize to get amplitudes
           u_norm, _, _ = sinkhorn(torch.from_numpy(power_matrix).unsqueeze(0))
           u_amp = torch.sqrt(u_norm).squeeze(0).numpy()

           currents_list.append(currents)
           u_exp_list.append(u_amp)
           u_the_list.append(U_target.squeeze(0).numpy())

           if (i + 1) % 100 == 0:
               print(f"Collected {i + 1}/{num_samples} samples")

   finally:
       upp.set_all_zero()
       upp.close()

   # Save dataset
   dataset = {
       'u_the': np.array(u_the_list),      # (B, N, N) complex
       'u_exp': np.array(u_exp_list),      # (B, N, N) power
       'currents': np.array(currents_list), # (B, P) mA
   }
   with open('experimental_calibration_data.pkl', 'wb') as f:
       pickle.dump(dataset, f)

Troubleshooting
---------------

Common Issues
^^^^^^^^^^^^^

**"Optical hardware not initialized"**
   Ensure ``switch_resource`` and ``q8iv_resource`` are provided and devices are connected.

**"Electrical hardware not initialized"**
   Ensure ``q8iv_resource`` is provided and Qontrol is connected.

**VISA resource not found**
   Use ``pyvisa`` to list resources: ``python -m pyvisa``

**Qontrol connection failed**
   Check serial port permissions: ``sudo usermod -a -G dialout $USER``

**Fidelity lower than expected**
   - Verify wavelength setting matches laser
   - Check fiber alignment and coupling
   - Ensure thermal stabilization time (``UPP_transient``) is sufficient
   - Measure shifter resistances to detect failed heaters

Device Mapping
^^^^^^^^^^^^^^

Custom channel mappings for non-standard fiber layouts:

.. code-block:: python

   upp = UniversalPhotonicProcessor(
       num_modes=6,
       mesh_type='bell',
       wavelength_nm=1550,
       imax=20.0,
       vmax=5.0,
       switch_resource=...,
       q8iv_resource=...,
       switch_channels=[2, 4, 6, 8, 10, 12],   # Physical input ports
       opm_channels=[1, 3, 5, 7, 9, 11],        # Physical output ports
       shifter_channels=[0, 1, 2, 3, 4, 5,      # Q8iv channels per shifter
                         6, 7, 8, 9, 10, 11,
                         12, 13, 14, 15, 16, 17,
                         18, 19, 20, 21, 22, 23,
                         24, 25, 26, 27, 28, 29],
   )
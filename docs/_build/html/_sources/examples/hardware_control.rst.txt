Hardware Control Examples
=========================

Examples for characterizing physical UPP devices.

Basic Hardware Characterization
-------------------------------

.. code-block:: python

   from calippo.control import UniversalPhotonicProcessor
   import numpy as np

   # Initialize with hardware
   upp = UniversalPhotonicProcessor(
       num_modes=6,
       mesh_type='bell',
       wavelength_nm=1550,
       imax=20.0,
       vmax=5.0,
       switch_resource='USB0::0x1313::0x804A::M00000001::INSTR',
       q8iv_resource='/dev/ttyUSB0',
       verbose=True,
   )

   try:
       # Measure shifter resistances
       print("Measuring phase shifter resistances...")
       resistances = upp.measure_shifter_resistances(test_current=2.0)
       print(f"Resistances: {resistances.mean():.1f} ± {resistances.std():.1f} Ω")
       print(f"Min/Max: {resistances.min():.1f} / {resistances.max():.1f} Ω")

       # Measure baseline transmission (zero currents)
       print("\nMeasuring baseline power matrix...")
       power_zero = upp.measure_power_matrix()
       print(f"Total power: {power_zero.sum():.2e} W")

       # Measure unitary amplitudes
       print("\nMeasuring unitary matrix...")
       unitary_zero = upp.measure_unitary_matrix()
       print(f"Unitary shape: {unitary_zero.shape}")
       print(f"Row sums: {unitary_zero.sum(axis=1)}")
       print(f"Col sums: {unitary_zero.sum(axis=0)}")

   finally:
       upp.close()

Testing Random Unitaries on Hardware
------------------------------------

.. code-block:: python

   from calippo.control import UniversalPhotonicProcessor
   from calippo.tools import get_haar_unitary, make_real_border, fidelity
   import torch
   import numpy as np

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
       num_tests = 20
       fidelities = []

       for i in range(num_tests):
           # Generate random target unitary
           U_target = get_haar_unitary(6, batch_size=1)
           U_target, _, _ = make_real_border(U_target)

           # Decompose using digital twin
           phases = upp.dtwin.phases_from_U(U_target)
           currents = upp.dtwin.currents_from_phases(phases).cpu().numpy().squeeze()

           # Apply to hardware
           upp.set_shifter_currents(currents)

           # Measure result
           U_measured = upp.measure_unitary_matrix()

           # Compute fidelity
           fid = fidelity(U_target.squeeze(0), torch.from_numpy(U_measured)).item()
           fidelities.append(fid)
           print(f"Test {i+1}/{num_tests}: Fidelity = {fid:.6f}")

       print(f"\nResults over {num_tests} random unitaries:")
       print(f"  Mean fidelity: {np.mean(fidelities):.6f}")
       print(f"  Std fidelity:  {np.std(fidelities):.6f}")
       print(f"  Min fidelity:  {np.min(fidelities):.6f}")
       print(f"  Max fidelity:  {np.max(fidelities):.6f}")

   finally:
       upp.set_all_zero()
       upp.close()

Building Calibration Dataset from Hardware
------------------------------------------

.. code-block:: python

   from calippo.control import UniversalPhotonicProcessor
   from calippo.tools import get_haar_unitary, make_real_border, sinkhorn
   import numpy as np
   import pickle
   import torch

   upp = UniversalPhotonicProcessor(
       num_modes=6,
       mesh_type='bell',
       wavelength_nm=1550,
       imax=20.0,
       vmax=5.0,
       switch_resource='USB0::0x1313::0x804A::M00000001::INSTR',
       q8iv_resource='/dev/ttyUSB0',
   )

   num_samples = 3000
   current_ampl = 10.0  # mA
   P = 30  # 6 * 5

   currents_list = []
   u_exp_list = []
   u_the_list = []

   try:
       for i in range(num_samples):
           if (i + 1) % 100 == 0:
               print(f"Progress: {i + 1}/{num_samples}")

           # Random target unitary
           U_target = get_haar_unitary(6, batch_size=1)
           U_target, _, _ = make_real_border(U_target)

           # Decompose and convert to currents
           phases = upp.dtwin.phases_from_U(U_target)
           currents = upp.dtwin.currents_from_phases(phases).cpu().numpy().squeeze()

           # Apply currents to hardware
           upp.set_shifter_currents(currents)

           # Measure power matrix
           power_matrix = upp.measure_power_matrix()

           # Normalize to get amplitudes (Sinkhorn)
           u_norm, _, _ = sinkhorn(torch.from_numpy(power_matrix).unsqueeze(0))
           u_amp = torch.sqrt(u_norm).squeeze(0).numpy()

           # Store
           currents_list.append(currents)
           u_exp_list.append(u_amp)
           u_the_list.append(U_target.squeeze(0).numpy())

   except KeyboardInterrupt:
       print("\nInterrupted by user")

   finally:
       upp.set_all_zero()
       upp.close()

   # Save dataset
   dataset = {
       'u_the': np.array(u_the_list),      # (B, N, N) complex
       'u_exp': np.array(u_exp_list),      # (B, N, N) amplitudes
       'currents': np.array(currents_list), # (B, P) mA
   }

   with open('hardware_calibration_dataset.pkl', 'wb') as f:
       pickle.dump(dataset, f)

   print(f"\nSaved {len(currents_list)} samples to hardware_calibration_dataset.pkl")

Digital Twin Only (No Hardware)
-------------------------------

The control module can be used without hardware for simulation:

.. code-block:: python

   from calippo.control import UniversalPhotonicProcessor
   from calippo.tools import get_haar_unitary, fidelity, make_real_border

   # Initialize WITHOUT hardware resources
   upp = UniversalPhotonicProcessor(
       num_modes=6,
       mesh_type='bell',
       wavelength_nm=1550,
       imax=20.0,
       vmax=5.0,
       # No switch_resource or q8iv_resource
   )

   # Digital twin is fully functional
   processor = upp.dtwin

   # Test decomposition
   U_target = get_haar_unitary(6, batch_size=1)
   U_target, _, _ = make_real_border(U_target)

   phases = processor.phases_from_U(U_target)
   currents = processor.currents_from_phases(phases)
   U_reconstructed = processor(currents)

   fid = fidelity(U_target, U_reconstructed)
   print(f"Digital twin fidelity: {fid.item():.6f}")

Custom Channel Mapping
----------------------

For non-standard fiber/OPM/Q8iv layouts:

.. code-block:: python

   upp = UniversalPhotonicProcessor(
       num_modes=6,
       mesh_type='bell',
       wavelength_nm=1550,
       imax=20.0,
       vmax=5.0,
       switch_resource='USB0::0x1313::0x804A::M00000001::INSTR',
       q8iv_resource='/dev/ttyUSB0',
       # Custom mappings (optional)
       switch_channels=[2, 4, 6, 8, 10, 12],      # Input fiber ports
       opm_channels=[1, 3, 5, 7, 9, 11],           # Output OPM ports
       shifter_channels=list(range(30)),           # Q8iv channels (default 0-29)
       switch_transient=0.3,                       # Faster switch
       UPP_transient=0.3,                          # Faster UPP settling
   )

Automated Characterization Script
---------------------------------

.. code-block:: python

   #!/usr/bin/env python3
   """
   Automated UPP characterization script.
   Run: python characterize_upp.py --modes 6 --mesh bell --samples 100
   """

   import argparse
   import numpy as np
   from calippo.control import UniversalPhotonicProcessor
   from calippo.tools import get_haar_unitary, make_real_border, fidelity

   def main():
       parser = argparse.ArgumentParser(description='UPP Characterization')
       parser.add_argument('--modes', type=int, default=6, help='Number of modes')
       parser.add_argument('--mesh', choices=['bell', 'clements'], default='bell')
       parser.add_argument('--samples', type=int, default=100, help='Test samples')
       parser.add_argument('--switch', type=str, required=True, help='Switch VISA resource')
       parser.add_argument('--q8iv', type=str, required=True, help='Q8iv serial port')
       parser.add_argument('--wavelength', type=int, default=1550, help='Wavelength (nm)')
       parser.add_argument('--imax', type=float, default=20.0, help='Current limit (mA)')
       parser.add_argument('--vmax', type=float, default=5.0, help='Voltage limit (V)')
       parser.add_argument('--output', type=str, default='characterization_results.npz')
       args = parser.parse_args()

       upp = UniversalPhotonicProcessor(
           num_modes=args.modes,
           mesh_type=args.mesh,
           wavelength_nm=args.wavelength,
           imax=args.imax,
           vmax=args.vmax,
           switch_resource=args.switch,
           q8iv_resource=args.q8iv,
       )

       results = {
           'fidelities': [],
           'currents': [],
           'target_unitaries': [],
           'measured_unitaries': [],
       }

       try:
           print(f"Characterizing {args.mesh.upper()} {args.modes}-mode UPP")
           print(f"Running {args.samples} random unitary tests...")

           for i in range(args.samples):
               U_target = get_haar_unitary(args.modes, batch_size=1)
               U_target, _, _ = make_real_border(U_target)

               phases = upp.dtwin.phases_from_U(U_target)
               currents = upp.dtwin.currents_from_phases(phases).cpu().numpy().squeeze()

               upp.set_shifter_currents(currents)
               U_measured = upp.measure_unitary_matrix()

               fid = fidelity(U_target.squeeze(0), torch.from_numpy(U_measured)).item()

               results['fidelities'].append(fid)
               results['currents'].append(currents)
               results['target_unitaries'].append(U_target.squeeze(0).numpy())
               results['measured_unitaries'].append(U_measured)

               if (i + 1) % 10 == 0:
                   print(f"  {i+1}/{args.samples}: fid={fid:.6f}")

           print(f"\nComplete. Mean fidelity: {np.mean(results['fidelities']):.6f}")

       finally:
           upp.set_all_zero()
           upp.close()

       # Save results
       np.savez(args.output, **results)
       print(f"Results saved to {args.output}")

   if __name__ == '__main__':
       main()
.. calippo documentation master file, created by
   sphinx-quickstart on Mon Dec 1 2026.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

calippo: **CALI**bration of **P**hotonics **P**r**O**cessors
=============================================================

**calippo** is a Python library for digital twin modeling, calibration, and control of
universal photonic processors based on rectangular Mach–Zehnder interferometer (MZI)
meshes. It provides differentiable, batched implementations of the **Clements** and **Bell**
architectures with full support for thermal cross-talk, non-linear phase shifters, and
unbalanced beam splitters.

.. image:: https://img.shields.io/badge/python-3.10%2B-blue
   :target: https://www.python.org/downloads/
   :alt: Python Version

.. image:: https://img.shields.io/badge/pytorch-2.0%2B-orange
   :target: https://pytorch.org/
   :alt: PyTorch Version

.. image:: https://img.shields.io/badge/license-MIT-green
   :target: https://opensource.org/licenses/MIT
   :alt: License

Key Features
------------

* **Two Mesh Architectures**: Clements (Optica 2016) and Bell (APL Photonics 2021) rectangular meshes
* **Physics-Accurate Modeling**: Thermal cross-talk with sign matrices, quartic non-linear phase shifters, unbalanced beam splitters
* **Differentiable & Batched**: Full PyTorch autograd support with vectorized forward/backward passes
* **Analytical Decomposition**: Clements unitary factorization for matrix-to-currents conversion
* **Calibration Pipeline**: Physics-informed initialization, LR finder, curriculum learning, checkpointing
* **Hardware Control**: High-level interface for Switch/OPM/Qontrol characterization

Architecture Overview
---------------------

.. mermaid::

   graph TD
       A[Digital Twin] --> B[Clements Mesh]
       A --> C[Bell Mesh]
       B --> D[Parameters]
       C --> D
       D --> E[static_phases]
       D --> F[xtalk matrix]
       D --> G[nl_factor]
       D --> H[sigma]
       E --> I[Forward Propagation]
       F --> I
       G --> I
       H --> I
       I --> J[Unitary / Amplitudes]
       J --> K[Calibration]
       K --> L[Training Pipeline]
       K --> M[Hardware Control]

Installation
------------

.. code-block:: bash

   pip install -e .

Requirements
^^^^^^^^^^^^

* Python 3.10+
* PyTorch 2.0+
* NumPy, SciPy, Matplotlib

For GPU support, install PyTorch with CUDA:

.. code-block:: bash

   pip install torch --index-url https://download.pytorch.org/whl/cu121

Quick Start
-----------

.. code-block:: python

   import torch
   from calippo.models import Bell
   from calippo.tools import get_haar_unitary, fidelity

   # Create a 6-mode Bell processor
   processor = Bell(
       n_modes=6,
       non_linear=True,
       unbalanced_beam_splitters=True,
       dtype=torch.float64,
   )

   # Generate a random target unitary
   U_target = get_haar_unitary(6, batch_size=1)

   # Decompose to phases and convert to currents
   phases = processor.phases_from_U(U_target)
   currents = processor.currents_from_phases(phases)

   # Forward propagation
   U_reconstructed = processor(currents)

   # Check fidelity
   print(f"Fidelity: {fidelity(U_target, U_reconstructed).item():.6f}")

Contents
--------

.. toctree::
   :maxdepth: 2
   :caption: User Guide

   getting_started
   models
   calibration
   tools
   control

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/models
   api/calibration
   api/tools
   api/control
   api/simulation

.. toctree::
   :maxdepth: 1
   :caption: Examples

   examples/basic_usage
   examples/calibration_workflow
   examples/hardware_control

.. toctree::
   :maxdepth: 1
   :caption: Reference

   changelog
   license

Indices and Tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
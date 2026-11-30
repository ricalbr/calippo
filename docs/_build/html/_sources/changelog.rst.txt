Changelog
=========

All notable changes to this project will be documented in this file.

The format is based on `Keep a Changelog <https://keepachangelog.com/en/1.0.0/>`_,
and this project adheres to `Semantic Versioning <https://semver.org/spec/v2.0.0.html>`.

[Unreleased]
------------

Added
^^^^^

* Initial release of calippo library
* Bell and Clements mesh architectures
* Physics-informed calibration pipeline
* Hardware control interface
* Synthetic data generation
* ReadTheDocs-compatible documentation

[0.1.0] - 2026-12-01
--------------------

Added
^^^^^

* **Models** (:mod:`calippo.models`):
  - :class:`Mesh` abstract base class with batched forward propagation
  - :class:`Bell` rectangular mesh (Bell et al., APL Photonics 2021)
  - :class:`Clements` rectangular mesh (Clements et al., Optica 2016)
  - Analytical Clements decomposition (:mod:`calippo.models.decomposition`)
  - Thermal cross-talk with sign matrices for both architectures
  - Non-linear (quartic) phase shifter model
  - Unbalanced beam splitter support
  - CUDA-compatible with float32/float64 precision

* **Calibration** (:mod:`calippo.calibration`):
  - :class:`TrainingConfig` for all hyperparameters
  - Physics-informed initialization via analytical decomposition
  - Learning rate finder (LR range test)
  - Curriculum learning (progressive unfreezing of nl_factor, sigma)
  - Crosstalk anomaly detection with hysteresis (:class:`CrosstalkManager`)
  - Stagnation escape with LR restart
  - Checkpointing (full state to CPU)
  - Reproducible seeded training
  - Mixed precision support (AMP)
  - Hybrid MSE + fidelity loss

* **Tools** (:mod:`calippo.tools`):
  - Sinkhorn normalization for doubly-stochastic matrices
  - Fidelity metrics (standard and amplitude-only)
  - Real-border transformation for unitaries
  - Haar random unitary generation
  - Device management utilities

* **Simulation** (:mod:`calippo.simulation`):
  - Physically plausible random calibration generation
  - Random current generation with uniform phase coverage
  - Complete synthetic dataset generation pipeline

* **Control** (:mod:`calippo.control`):
  - :class:`UniversalPhotonicProcessor` for hardware orchestration
  - Lfiber Switch + Santec OPM150 + Qontrol Q8iv integration
  - Power matrix measurement
  - Unitary amplitude reconstruction (Sinkhorn + sqrt)
  - Phase shifter resistance characterization
  - Current application and zeroing

* **Documentation**:
  - ReadTheDocs-compatible Sphinx documentation
  - API reference for all modules
  - User guide with examples
  - Architecture documentation

Changed
^^^^^^^

* N/A (initial release)

Deprecated
^^^^^^^^^^

* N/A

Removed
^^^^^^^

* N/A

Fixed
^^^^^

* N/A

Security
^^^^^^^^

* N/A
Models
======

The :mod:`calippo.models` package provides digital twin implementations for universal
photonic processor architectures.

Module Structure
----------------

.. code-block:: text

   calippo.models
   ├── __init__.py          # Public exports: Mesh, Bell, Clements
   ├── base.py              # Abstract base class Mesh
   ├── bell.py              # Bell rectangular mesh
   ├── clements.py          # Clements rectangular mesh
   └── decomposition.py     # MZI primitives & Clements decomposition

Base Class: Mesh
----------------

.. autoclass:: calippo.models.base.Mesh
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:
   :exclude-members: _build_mixing_structure, _compute_mixing_layer, _compute_column_couplers,
                     _refresh_mixing_layer, _propagate, _generate_xtalk_sign, _generate_masks,
                     _generate_phase_map, _validate_calibration, minimize_currents,
                     _forward_sparse, _sparse_mv, _sparse_addmm, _sparse_remap_xtalk,
                     _dense_fallback, _mix_const, _mix_index, _phase_pos

The :class:`calippo.models.base.Mesh` class is an abstract base class that defines the common
interface, parameter management, and batched forward propagation shared across all mesh
architectures.

Key Parameters
^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Parameter
     - Description
   * - ``n_modes``
     - Number of optical modes (must be even)
   * - ``calibration_file``
     - Path to pickle calibration file, or None for ideal initialization
   * - ``non_linear``
     - Enable quartic current-to-phase non-linearity
   * - ``unbalanced_beam_splitters``
     - Allow beam splitter angles (sigma) to be learned
   * - ``device``
     - Compute device ('cuda', 'cpu', or torch.device)
   * - ``dtype``
     - Real precision: torch.float32 or torch.float64 (default)

Learnable Parameters
^^^^^^^^^^^^^^^^^^^^

All parameters are registered as ``torch.nn.Parameter`` for gradient-based optimization:

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Parameter
     - Shape
     - Description
   * - ``static_phases``
     - ``(P,)``
     - Fixed phase offsets in rad
   * - ``xtalk``
     - ``(P, P)``
     - Thermal cross-talk matrix in rad/mA²
   * - ``nl_factor``
     - ``(P,)``
     - Quartic non-linear coefficient in rad/mA⁴
   * - ``sigma``
     - ``(P/2,)``
     - Beam splitter angles in rad (when unbalanced_beam_splitters=True)

Where ``P = N(N-1)`` is the number of phase shifters.

Buffers (Non-Trainable)
^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Buffer
     - Description
   * - ``static_phases_mask``
     - Boolean mask for active static phases
   * - ``xtalk_mask``
     - Boolean mask for active cross-talk entries
   * - ``xtalk_sign``
     - Sign matrix {-1, 0, +1} for cross-talk interactions
   * - ``phase_map``
     - Remapping matrix for Bell architecture (None for Clements)
   * - ``M``
     - Precomputed mixing layer matrices
   * - Various sparse indices
     - Precomputed for efficient sparse forward pass

Public Methods
^^^^^^^^^^^^^^

.. autosummary::
   :toctree: generated/
   :template: custom-class-template.rst

   calippo.models.base.Mesh.phases_from_currents
   calippo.models.base.Mesh.currents_from_phases
   calippo.models.base.Mesh.U_from_phases
   calippo.models.base.Mesh.phases_from_U
   calippo.models.base.Mesh.forward
   calippo.models.base.Mesh.export_calibration
   calippo.models.base.Mesh.load_calibration
   calippo.models.base.Mesh.read_calibration

Bell Architecture
-----------------

.. autoclass:: calippo.models.bell.Bell
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

The **Bell** mesh implements the rectangular architecture from Bell et al., APL Photonics 6.7
(2021): 070804. It builds on the Clements decomposition with a phase remapping to the Bell
phase ordering.

Key Differences from Clements
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* **Phase remapping**: External phases are remapped via ``phase_map`` (Clements → Bell ordering)
* **Mixing layers**: N+1 layers (vs 2N for Clements) formed by merging adjacent column couplers
* **Cross-talk structure**: Column-based with differential MZI arms on edge columns
* **Propagation**: Vectorized over N phase screens with folded batch dimension

Static Methods
^^^^^^^^^^^^^^

.. autosummary::
   :toctree: generated/

   calippo.models.bell.Bell.bell_xtalk_sign
   calippo.models.bell.Bell.make_remap

Clements Architecture
---------------------

.. autoclass:: calippo.models.clements.Clements
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

The **Clements** mesh implements the rectangular architecture from Clements et al., Optica 3.12
(2016): 1460-1465. It uses the standard Clements phase ordering and analytical decomposition.

Key Characteristics
^^^^^^^^^^^^^^^^^^^

* **Phase ordering**: Internal phases first (column-wise), then external phases
* **Mixing layers**: 2N layers (each MZI contributes two identical coupler matrices)
* **Cross-talk structure**: Layer-based with internal/external shifter distinction
* **Propagation**: 2N phase screens with precomputed phase positions

Static Methods
^^^^^^^^^^^^^^

.. autosummary::
   :toctree: generated/

   calippo.models.clements.Clements.clements_xtalk_sign

Decomposition Module
--------------------

.. automodule:: calippo.models.decomposition
   :members:
   :undoc-members:
   :show-inheritance:

The :mod:`calippo.models.decomposition` module provides the analytical Clements decomposition
used by both architectures for ``phases_from_U``.

MZI Matrix Conventions
^^^^^^^^^^^^^^^^^^^^^^

The 2×2 MZI transfer matrix for modes ``m, n`` with internal phase ``θ``, external phase ``φ``,
and beam splitter angle ``σ``:

.. math::

   T_{m,m} &= e^{i\phi}(e^{i\theta}\cos^2\sigma - \sin^2\sigma) \\
   T_{m,n} &= i e^{i\theta/2}\cos(\theta/2)\sin(2\sigma) \\
   T_{n,m} &= i e^{i(\phi+\theta/2)}\cos(\theta/2)\sin(2\sigma) \\
   T_{n,n} &= \cos^2\sigma - e^{i\theta}\sin^2\sigma

All other entries are identity.

Decomposition Algorithm
^^^^^^^^^^^^^^^^^^^^^^^

The batched Clements decomposition factorizes a unitary :math:`U` as:

.. math::

   U = D \prod_{k=1}^{K} T_k

where :math:`D` is a diagonal unitary and each :math:`T_k` is a right-multiplication MZI
matrix. The algorithm uses in-place row/column updates on a working matrix ``W``.

Architecture Comparison
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Feature
     - Clements
     - Bell
   * - **Architecture**
     - **Clements** (rectangular MZI mesh)
     - **Bell** (rectangular MZI mesh with phase remapping)
   * - Reference
     - Optica 3.12 (2016)
     - APL Photonics 6.7 (2021)
   * - Mixing layers
     - 2N
     - N+1
   * - Phase remapping
     - None (identity)
     - Clements → Bell via ``phase_map``
   * - Cross-talk sign
     - Layer-based (internal/external)
     - Column-based (differential on edges)
   * - Propagation
     - 2N screens, precomputed positions
     - N screens, folded batch GEMM
   * - Decomposition
     - Direct Clements phases
     - Clements phases + remapping
   * - Recommended for
     - Standard rectangular meshes
     - Bell-architecture chips, calibration work

Choosing an Architecture
------------------------

* Use **Clements** for standard rectangular MZI meshes with the conventional phase ordering
* Use **Bell** for processors implementing the Bell rectangular mesh, or when doing calibration
  work (the calibration pipeline is optimized for Bell)

Both architectures share the same parameter structure and calibration file format, so models
can be interchanged for the same physical chip by loading the appropriate calibration.
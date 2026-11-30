API Reference: calippo.models
=============================

.. automodule:: calippo.models
   :members:
   :undoc-members:
   :show-inheritance:

Mesh (Base Class)
-----------------

.. autoclass:: calippo.models.Mesh
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:
   :exclude-members: _build_mixing_structure, _compute_mixing_layer, _compute_column_couplers,
                     _refresh_mixing_layer, _propagate, _generate_xtalk_sign, _generate_masks,
                     _generate_phase_map, _validate_calibration, minimize_currents,
                     _forward_sparse, _sparse_mv, _sparse_addmm, _sparse_remap_xtalk,
                     _dense_fallback

Bell
----

.. autoclass:: calippo.models.Bell
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

Clements
--------

.. autoclass:: calippo.models.Clements
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

Decomposition
-------------

.. automodule:: calippo.models.decomposition
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: calippo.models.decomposition.MZIOp
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: calippo.models.decomposition.ClementsDecompositionMixin
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:
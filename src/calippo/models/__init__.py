"""
Photonic processor models for Universal Photonic Processors (UPP).

This package provides digital twin models for photonic mesh architectures:
- Clements: Rectangular mesh (Clements et al., Optica 2016)
- Bell: Bell rectangular mesh (Bell et al., APL Photonics 2021)

Both support:
- Batched optical propagation
- Thermal cross-talk modeling with sign matrices
- Analytical unitary decomposition (Clements algorithm)
- Non-linear thermal phase shifters
- Unbalanced beam splitters
- CUDA-compatible training with mixed precision
"""

from __future__ import annotations

from calippo.models.base import Mesh
from calippo.models.bell import Bell
from calippo.models.clements import Clements

__all__ = [
    "Mesh",
    "Bell",
    "Clements",
]

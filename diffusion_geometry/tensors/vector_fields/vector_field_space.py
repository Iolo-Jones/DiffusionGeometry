"""
Vector field space descriptor for diffusion geometry.

The space of vector fields.
"""

from __future__ import annotations

import numpy as np

from diffusion_geometry.tensors.base_tensor.base_tensor_space import BaseTensorSpace

from .vector_field import VectorField


class VectorFieldSpace(BaseTensorSpace):
    """
    Space of vector fields 𝔛(M).

    Vector fields have dim components per point, stored as n1 * dim coefficients.
    """

    element = VectorField

    @property
    def degree(self) -> int:
        return 1

    @property
    def component_dim(self) -> int:
        return self.dg.dim

    def components(self, fields) -> np.ndarray:
        """
        Pointwise carré du champ components for vector fields, Γ(dxᵢ, dxⱼ).
        """
        return fields.gamma_coords

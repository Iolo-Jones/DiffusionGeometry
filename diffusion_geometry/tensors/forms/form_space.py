"""
Form space descriptor for diffusion geometry.

The space of differential k-forms.
"""

from __future__ import annotations

from math import comb
from typing import TYPE_CHECKING

from diffusion_geometry.tensors.base_tensor.base_tensor_space import BaseTensorSpace


if TYPE_CHECKING:
    import numpy as np
    from diffusion_geometry.core import DiffusionGeometry
    from .form import Form


class FormSpace(BaseTensorSpace):
    """
    Space of differential k-forms Ωᵏ(M).

    Forms of degree k have C(dim, k) components per point.
    """

    def __init__(self, dg: "DiffusionGeometry", degree: int) -> None:
        super().__init__(dg)
        assert (
            1 <= degree <= dg.dim
        ), f"Form degree k={degree} must be between 1 and {dg.dim}"
        self._degree = degree

    def __repr__(self) -> str:
        return (
            f"FormSpace(degree={self.degree}, dim={self.dim})"
        )

    @property
    def degree(self) -> int:
        """Degree of the differential forms."""
        return self._degree

    @property
    def component_dim(self) -> int:
        return comb(self.dg.dim, self.degree)

    def components(self, fields) -> np.ndarray:
        """
        Pointwise carré du champ components for k-forms, Γᵏ(x) = (Γ(x; dx_J1, dx_J2)) with J1, J2 in C(d, k).
        """
        return fields.gamma_coords_compound(self.degree)

    def wrap(self, coeffs: "np.ndarray") -> "Form":
        from .form import Form

        return Form(self, coeffs, degree=self.degree)

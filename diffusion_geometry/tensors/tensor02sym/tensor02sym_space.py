"""
Space of symmetric (0,2)-tensors for diffusion geometry.
"""

from __future__ import annotations

import numpy as np

from diffusion_geometry.core import gamma_02_sym
from diffusion_geometry.tensors.base_tensor.base_tensor_space import BaseTensorSpace
from diffusion_geometry.utils.basis_utils import expand_symmetric_tensor_coeffs

from .tensor02sym import Tensor02Sym


class Tensor02SymSpace(BaseTensorSpace):
    """
    Space of symmetric (0,2)-tensors Sym²(Ω¹(M)) ⊂ Ω⁰²(M).

    Symmetric tensors have dim*(dim+1)/2 independent components per point,
    fewer than the dim² used by general (0,2)-tensors.
    """

    element = Tensor02Sym

    @property
    def component_dim(self) -> int:
        return self.dg.dim * (self.dg.dim + 1) // 2

    def components(self, fields) -> np.ndarray:
        """
        Pointwise metric components for symmetric (0,2)-tensors.
        """
        return gamma_02_sym(fields.gamma_coords)

    def metric_apply(self, a_coeffs, b_coeffs) -> np.ndarray:
        """Pointwise g(A, B) of the full (0,2)-tensors."""
        a, b = (expand_symmetric_tensor_coeffs(c, self.dg.dim) for c in (a_coeffs, b_coeffs))
        return self.dg.tensor02_space.metric_apply(a, b)

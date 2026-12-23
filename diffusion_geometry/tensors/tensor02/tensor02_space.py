"""
The space of general (0,2)-tensors for diffusion geometry.
"""

from __future__ import annotations

import numpy as np

from diffusion_geometry._array import contract
from diffusion_geometry.core import gamma_02
from diffusion_geometry.tensors.base_tensor.base_tensor_space import BaseTensorSpace

from .tensor02 import Tensor02


class Tensor02Space(BaseTensorSpace):
    """
    Space of general (0,2)-tensors Ω⁰²(M).

    General (0,2)-tensors have dim² independent components per point. Compare with Tensor02SymSpace
    for symmetric tensors which use fewer components.
    """

    element = Tensor02

    @property
    def component_dim(self) -> int:
        return self.dg.dim**2

    def components(self, fields) -> np.ndarray:
        """
        Pointwise carré du champ components for (0,2)-tensors, Γ(dxᵢ ⊗ dxⱼ, dxₖ ⊗ dxₗ) = Γⁱᵏ(x) Γʲˡ(x).
        """
        return gamma_02(fields.gamma_coords)

    def metric_apply(self, a_coeffs, b_coeffs) -> np.ndarray:
        """
        Pointwise g(A, B) = ∑ A_jk Γʲᴶ Γᵏᴷ B_JK, without the dim² × dim² matrices Γʲᴶ Γᵏᴷ.
        """
        shape, gamma = (self.dg.n, self.dg.dim, self.dg.dim), self.dg.cache.gamma_coords
        a, b = (
            self.wrap(coeffs).to_pointwise_basis().reshape(coeffs.shape[:-1] + shape)
            for coeffs in (a_coeffs, b_coeffs)
        )
        return self.dg._regularise(contract("...pjk,pjJ,pkK,...pJK->...p", a, gamma, gamma, b))

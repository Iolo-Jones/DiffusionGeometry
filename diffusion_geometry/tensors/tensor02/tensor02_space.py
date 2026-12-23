"""
The space of general (0,2)-tensors for diffusion geometry.
"""

from __future__ import annotations

import numpy as np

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

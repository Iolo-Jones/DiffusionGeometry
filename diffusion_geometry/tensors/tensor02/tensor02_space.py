"""
The space of general (0,2)-tensors for diffusion geometry.
"""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING

from diffusion_geometry.core import gamma_02
from diffusion_geometry.tensors.base_tensor.base_tensor_space import BaseTensorSpace


if TYPE_CHECKING:
    import numpy as np
    from .tensor02 import Tensor02


class Tensor02Space(BaseTensorSpace):
    """
    Space of general (0,2)-tensors Ω⁰²(M).

    General (0,2)-tensors have dim² independent components per point. Compare with Tensor02SymSpace
    for symmetric tensors which use fewer components.
    """

    @property
    def component_dim(self) -> int:
        return self.dg.dim**2

    @property
    def cdc_components(self) -> "np.ndarray":
        """
        Pointwise carré du champ components for (0,2)-tensors, Γ(dxᵢ ⊗ dxⱼ, dxₖ ⊗ dxₗ) = Γⁱᵏ(x) Γʲˡ(x).
        """
        return gamma_02(self.dg.cache.gamma_coords)

    def wrap(self, coeffs: "np.ndarray") -> "Tensor02":
        from .tensor02 import Tensor02

        return Tensor02(self, coeffs)

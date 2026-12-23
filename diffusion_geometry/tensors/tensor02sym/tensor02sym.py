"""
Symmetric (0,2)-tensor for diffusion geometry.
"""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from diffusion_geometry.tensors.base_tensor.base_tensor import Tensor
from diffusion_geometry.utils.basis_utils import expand_symmetric_tensor_coeffs


if TYPE_CHECKING:
    from diffusion_geometry.core import DiffusionGeometry
    from diffusion_geometry import operators
    from .tensor02sym_space import Tensor02SymSpace
    from diffusion_geometry.tensors import Tensor02


class Tensor02Sym(Tensor):
    """
    A symmetric (0,2)-tensor S ∈ Sym²(Ω¹(M)).

    Symmetric (0,2)-tensors are represented as linear combinations of the basis
    of symmetric products {φ_i (dx_j ⊗ dx_k + dx_k ⊗ dx_j)}.
    """

    # -------------------------------------------------------------------------
    # Factory methods
    # -------------------------------------------------------------------------

    @staticmethod
    def _space_on(dg: "DiffusionGeometry") -> "Tensor02SymSpace":
        return dg.tensor02sym_space

    # -------------------------------------------------------------------------
    # Properties
    # -------------------------------------------------------------------------

    @cached_property
    def full_tensor(self) -> "Tensor02":
        """Full (0,2)-tensor view of this symmetric tensor, cached."""
        coeffs_full = expand_symmetric_tensor_coeffs(
            self.coeffs, self.dg.n_coefficients, self.dg.dim
        )
        return self.dg.tensor02_space.wrap(coeffs_full)

    # -------------------------------------------------------------------------
    # Ambient space action
    # -------------------------------------------------------------------------

    def to_ambient(self) -> np.ndarray:
        """Embed symmetric tensor into full (0,2)-tensor space, then convert."""
        return self.full_tensor.to_ambient()

    # -------------------------------------------------------------------------
    # Action
    # -------------------------------------------------------------------------

    def __call__(self, X, Y=None):
        """Delegate to the cached full (0,2)-tensor representation."""
        return self.full_tensor(X, Y)

    @cached_property
    def operator(self) -> "operators.LinearOperator":
        """Operator form α^{op}: 𝔛(M) → 𝔛(M), computed via full tensor."""
        return self.full_tensor.operator

    # -------------------------------------------------------------------------
    # Transpose
    # -------------------------------------------------------------------------

    def transpose(self) -> "Tensor02Sym":
        """
        Return the transpose of this symmetric (0,2)-tensor.

        Since the tensor is symmetric, T^T = T, so this returns self.
        """
        return self

    @property
    def T(self) -> "Tensor02Sym":
        """Alias for transpose()."""
        return self.transpose()

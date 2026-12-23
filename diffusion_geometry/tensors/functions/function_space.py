"""
Function space descriptor for diffusion geometry.

The space of scalar functions.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np

from diffusion_geometry._array import integrate, ones, pinv
from diffusion_geometry.tensors.base_tensor.base_tensor_space import BaseTensorSpace

from .function import Function


class FunctionSpace(BaseTensorSpace):
    """
    Space of scalar functions A (or L²(M, μ)).

    Functions have coefficient dimension n0 (the number of function basis elements),
    which may differ from n1 used by higher-order tensors.
    """

    element = Function

    # -------------------------------------------------------------------------
    # Properties
    # -------------------------------------------------------------------------

    @property
    def degree(self) -> int:
        return 0

    @property
    def dim(self) -> int:
        """Number of coefficients n_function_basis for the function space."""
        return self.dg.n_function_basis

    @property
    def component_dim(self) -> int:
        return 1

    def components(self, fields) -> np.ndarray:
        """
        Pointwise metric components for functions (always 1 at each point).
        """
        return ones(len(fields.function_basis), fields.function_basis)[:, None, None]

    # -------------------------------------------------------------------------
    # Metric and Gram matrix
    # -------------------------------------------------------------------------

    def metric_apply(self, a_coeffs: np.ndarray, b_coeffs: np.ndarray) -> np.ndarray:
        """Pointwise inner product of functions, the values of f g at each point."""
        f, g = self.wrap(a_coeffs), self.wrap(b_coeffs)
        return f.to_pointwise_basis() * g.to_pointwise_basis()

    @cached_property
    def gram(self) -> np.ndarray:
        """Gram matrix ⟨φ_i, φ_I⟩ = ∫ φ_i φ_I dμ. Shape: [n0, n0]"""
        u = self.dg.function_basis
        return integrate("p,pi,pI->iI", self.dg.measure, u, u)

    @cached_property
    def coefficient_gram_inv(self) -> np.ndarray:
        """Pseudo-inverse of the Gram matrix of the first n1 functions. Shape: [n1, n1]"""
        n1 = self.dg.n_coefficients
        return pinv(self.gram[:n1, :n1], self.dg.rcond)

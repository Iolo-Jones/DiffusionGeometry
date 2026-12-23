"""
Function tensor for diffusion geometry.

Represents a scalar function (0-form).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from diffusion_geometry._array import asarray, ones
from diffusion_geometry.tensors.base_tensor.base_tensor import Tensor
from diffusion_geometry.utils.basis_conversions import _from_pointwise_basis

if TYPE_CHECKING:
    from diffusion_geometry.core import DiffusionGeometry
    from diffusion_geometry.tensors import Form, Tensor02Sym, VectorField

    from .function_space import FunctionSpace


class Function(Tensor):
    """
    A scalar function f ∈ A on the space.

    Functions are represented as linear combinations of the basis of
    coefficient functions {φ_i}.
    """

    # -------------------------------------------------------------------------
    # Factory methods
    # -------------------------------------------------------------------------

    @staticmethod
    def _space_on(dg: "DiffusionGeometry") -> "FunctionSpace":
        return dg.function_space

    @classmethod
    def from_pointwise_basis(
        cls,
        data: np.ndarray,
        dg: "DiffusionGeometry",
        *,
        alpha: float | None = None,
    ) -> "Function":
        """
        Fit sample values f by a linear combination ∑ᵢ cᵢ φᵢ.

        The fit measures squared error with the integration weights of dg.
        A single constant basis function gives their weighted mean.

        Parameters
        ----------
        data : ndarray, shape (..., n)
            One function value per sample point, or a batch of such signals.
        dg : DiffusionGeometry
            Geometry supplying the n sample weights and the basis {φᵢ}.
        alpha : float, optional
            Add the Tikhonov penalty α‖c‖² to the squared error, for α > 0. By
            default we omit directions whose Gram eigenvalue is at most dg.rcond.

        Returns
        -------
        Function
            Fitted function with coefficients of shape (..., dg.n_function_basis).
            Use to_pointwise_basis() to evaluate the fit at the sample points.
        """
        data = asarray(data, dg.function_basis)
        assert (
            data.shape[-1:] == (dg.n,)
        ), f"Function data must have last dimension {dg.n}, got {data.shape}"

        # The shared fitting routine treats a scalar as a field with one component.
        coeffs = _from_pointwise_basis(data[..., None], dg.function_space, alpha)
        return dg.function_space.wrap(coeffs)

    # -------------------------------------------------------------------------
    # Ambient space action
    # -------------------------------------------------------------------------

    def to_ambient(self) -> np.ndarray:
        """Convert to ambient function representation (same as pointwise)."""
        return self.to_pointwise_basis()

    # -------------------------------------------------------------------------
    # Arithmetic
    # -------------------------------------------------------------------------

    def _constant(self, scalars: np.ndarray) -> "Function":
        """The constant functions with the given values, of shape (..., 1)."""
        one = self.dg.function(ones(self.dg.n, self.dg.function_basis))
        return self.space.wrap(scalars * one.coeffs)

    def __add__(self, other):
        """Add a function, a constant, or one constant per batch element."""
        scalars = self._batch_scalars(other)
        if scalars is not None:
            other = self._constant(scalars)
        return super().__add__(other)

    def __rtruediv__(self, other):
        """Divide a constant, or one constant per batch element, by this function."""
        scalars = self._batch_scalars(other)
        return NotImplemented if scalars is None else self._constant(scalars) / self

    def __pow__(self, other):
        """
        Pointwise exponentiation fᵖ.

        Parameters
        ----------
        other : scalar
            The exponent p.

        Returns
        -------
        f_pow : Function
            The resulting function fᵖ.
        """
        if np.isscalar(other):
            return self.dg.function(self.to_pointwise_basis() ** other)
        return NotImplemented

    # -------------------------------------------------------------------------
    # Differential operators
    # -------------------------------------------------------------------------

    def grad(self) -> "VectorField":
        """Apply the gradient operator ∇ : A ↦ 𝔛(M)."""
        return self.dg.grad(self)

    def d(self) -> "Form":
        """Apply the exterior derivative d : A ↦ Ω¹(M)."""
        return self.dg.d(0)(self)

    def up_laplacian(self) -> "Function":
        """Apply the standard Laplacian Δ : A ↦ A."""
        return self.dg.up_laplacian(0)(self)

    def laplacian(self) -> "Function":
        """Apply the standard Laplacian f ↦ Δf."""
        return self.dg.up_laplacian(0)(self)

    def hessian(self) -> "Tensor02Sym":
        """Apply the Hessian operator Hess : A ↦ Sym²(Ω¹(M))."""
        return self.dg.hessian(self)

    def hodge_decomposition(self):
        """
        Hodge decomposition components.

        For functions, returns (coexact_potential, harmonic_part).
        """
        coexact_potential = self.dg.down_laplacian(1).inverse()(self.d())
        coexact_part = coexact_potential.codifferential()

        harmonic_part = self - coexact_part
        return coexact_potential, harmonic_part

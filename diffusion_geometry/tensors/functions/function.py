"""
Function tensor for diffusion geometry.

Represents a scalar function (0-form).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from diffusion_geometry._array import asarray, namespace
from diffusion_geometry.tensors.base_tensor.base_tensor import Tensor
from diffusion_geometry.utils.basis_conversions import (
    _from_pointwise_basis,
    _to_pointwise_basis,
)
from diffusion_geometry.utils.batch_utils import _infer_batch_shape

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

    def __init__(self, space: "FunctionSpace", coeffs: np.ndarray):
        from .function_space import FunctionSpace

        if not isinstance(space, FunctionSpace):
            raise TypeError(
                "Function requires a FunctionSpace; " f"got {type(space).__name__}."
            )

        coeffs_arr, batch_shape = _infer_batch_shape(
            coeffs, (space.dg.n_function_basis,), name="Function"
        )
        super().__init__(space, coeffs_arr, rank=None, batch_shape=batch_shape)

    def __repr__(self):
        return (
            f"Function(space={self.space!r}, shape={self.shape}, "
            f"batch_shape={self.batch_shape}, dg.n={self.dg.n}, dg.dim={self.dg.dim})"
        )

    # -------------------------------------------------------------------------
    # Properties
    # -------------------------------------------------------------------------

    @property
    def degree(self) -> int:
        """Return the differential form degree (0 for functions)."""
        return 0

    # -------------------------------------------------------------------------
    # Factory methods
    # -------------------------------------------------------------------------

    @classmethod
    def from_coeffs(cls, coeffs: np.ndarray, dg: "DiffusionGeometry") -> "Function":
        """Create a function from coefficients in the basis {φ_i}."""
        return dg.function_space.wrap(coeffs)

    @classmethod
    def from_pointwise_basis(
        cls,
        data: np.ndarray,
        dg: "DiffusionGeometry",
        *,
        method="cutoff",
        cutoff=None,
        alpha=None,
    ) -> "Function":
        """
        Fit sample values f by a linear combination ∑ᵢ cᵢ φᵢ.

        The fit measures squared error with the integration weights of dg.
        With a single constant basis function, ordinary least squares gives
        the weighted mean of the observations.

        Parameters
        ----------
        data : ndarray, shape (..., n)
            One function value per sample point, or a batch of such signals.
        dg : DiffusionGeometry
            Geometry supplying the n sample weights and the basis {φᵢ}.
        method : {"cutoff", "tikhonov", "direct"}
            Cutoff omits poorly resolved directions in the basis.
            Tikhonov adds α‖c‖² to the squared error. Direct fits all
            directions and requires linearly independent basis functions.
        cutoff : float, optional
            Keep Gram eigenvalues above this threshold (default dg.rcond).
        alpha : float, optional
            Positive coefficient penalty required for Tikhonov.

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
        coeffs = _from_pointwise_basis(
            data[..., None], dg.function_space, method=method, cutoff=cutoff, alpha=alpha
        )
        return dg.function_space.wrap(coeffs)

    # -------------------------------------------------------------------------
    # Basis conversion
    # -------------------------------------------------------------------------

    def to_pointwise_basis(self) -> np.ndarray:
        """
        Convert to pointwise function values at sample points.

        Returns
        -------
        ndarray
            Array of function values at sample points.
            Shape: batch_shape + (dg.n,)
        """
        if self._data_cache is None:
            # We treat the function values as having a component dimension of 1
            # to be compatible with the shared helper _to_pointwise_basis.
            # The helper returns shape (..., n * 1), which is equivalent to (..., n).
            self._data_cache = _to_pointwise_basis(
                self.coeffs, self.space, basis_count=self.dg.n_function_basis
            )
        return self._data_cache

    # -------------------------------------------------------------------------
    # Ambient space action
    # -------------------------------------------------------------------------

    def to_ambient(self) -> np.ndarray:
        """Convert to ambient function representation (same as pointwise)."""
        return self.to_pointwise_basis()

    # -------------------------------------------------------------------------
    # Arithmetic
    # -------------------------------------------------------------------------

    def _constant_from_batch_scalars(
        self, scalars: np.ndarray, batch_shape: tuple[int, ...]
    ) -> "Function":
        """Construct a constant function batch from scalar batch values."""
        constant_data = namespace(scalars).broadcast_to(
            scalars[..., np.newaxis], batch_shape + (self.dg.n,)
        )
        return Function.from_pointwise_basis(constant_data, self.dg)

    def __add__(self, other):
        """
        Add a function or numeric batch-wise constants.

        Parameters
        ----------
        other : Function, scalar, or array-like
            The object to add.

        Returns
        -------
        Function
            The resulting sum.
        """
        batch_scalars = self._broadcast_batch_scalars(other)
        if batch_scalars is not None:
            scalars, target_batch_shape = batch_scalars
            other_function = self._constant_from_batch_scalars(
                scalars, target_batch_shape
            )
            coeffs = self._broadcast_coeffs_to_batch(target_batch_shape)
            return self.space.wrap(coeffs + other_function.coeffs)
        return super().__add__(other)

    def __rtruediv__(self, other):
        """
        Divide numeric batch-wise constants by this function.
        """
        batch_scalars = self._broadcast_batch_scalars(other)
        if batch_scalars is None:
            return NotImplemented

        scalars, target_batch_shape = batch_scalars
        numerator = self._constant_from_batch_scalars(scalars, target_batch_shape)
        return numerator / self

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
            data = self.to_pointwise_basis()
            powered_data = data ** other
            return Function.from_pointwise_basis(powered_data, self.dg)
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

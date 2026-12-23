"""
Base tensor class and utilities for diffusion geometry.

This module provides the abstract Tensor base class and utility functions
for coefficient array handling that are shared across all tensor types.
"""

from __future__ import annotations

import operator
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from diffusion_geometry._array import asarray, is_torch, namespace
from diffusion_geometry.utils.basis_conversions import (
    _from_pointwise_basis,
    _to_pointwise_basis,
)
from diffusion_geometry.utils.batch_utils import compatible_batches

if TYPE_CHECKING:
    from diffusion_geometry.core import DiffusionGeometry

    from .base_tensor_space import BaseTensorSpace


def _is_function(x) -> bool:
    """Whether x is a scalar function, which acts on tensors by multiplication."""
    return isinstance(x, Tensor) and x.degree == 0


class Tensor:
    """
    Base class for tensor objects.

    Tensors are represented as linear combinations of the basis of
    coefficient functions {φ_i} and their derivatives.
    """

    __array_priority__ = 1000

    def __init__(self, space: "BaseTensorSpace", coeffs: np.ndarray):
        coeffs = asarray(coeffs, space.dg.function_basis)
        assert coeffs.shape[-1:] == (space.dim,), (
            f"{type(self).__name__} coefficients must have trailing shape "
            f"({space.dim},), got {tuple(coeffs.shape)}"
        )
        self._space = space
        self._coeffs = coeffs.clone() if is_torch(coeffs) else coeffs.copy()

    def __repr__(self) -> str:
        return f"{type(self).__name__}(space={self.space!r}, batch_shape={self.batch_shape})"

    # -------------------------------------------------------------------------
    # Properties
    # -------------------------------------------------------------------------

    @property
    def coeffs(self) -> np.ndarray:
        """Coefficients in the tensor space basis. Shape: [..., space.dim]"""
        return self._coeffs

    @property
    def batch_shape(self) -> tuple[int, ...]:
        """Batch dimensions preceding the coefficient axis."""
        return tuple(self._coeffs.shape[:-1])

    @property
    def shape(self) -> tuple:
        """Shape of the coefficients."""
        return self._coeffs.shape

    @property
    def space(self) -> "BaseTensorSpace":
        """Tensor space this tensor lives in."""
        return self._space

    @property
    def dg(self) -> "DiffusionGeometry":
        """Parent DiffusionGeometry instance."""
        return self._space.dg

    @property
    def degree(self) -> int | None:
        """Degree k of a k-form, 0 for functions and 1 for vector fields."""
        return self._space.degree

    # -------------------------------------------------------------------------
    # Factory methods
    # -------------------------------------------------------------------------

    @staticmethod
    def _space_on(dg: "DiffusionGeometry") -> "BaseTensorSpace":
        """The space of all tensors of this type on dg."""
        raise NotImplementedError

    @classmethod
    def from_coeffs(cls, coeffs: np.ndarray, dg: "DiffusionGeometry") -> "Tensor":
        """Create a tensor from coefficients of shape (..., space.dim)."""
        return cls._space_on(dg).wrap(coeffs)

    @classmethod
    def from_pointwise_basis(cls, data: np.ndarray, dg: "DiffusionGeometry") -> "Tensor":
        """Fit a tensor to components at each point, of shape (..., dg.n, components)."""
        space = cls._space_on(dg)
        return space.wrap(_from_pointwise_basis(data, space))

    # -------------------------------------------------------------------------
    # Indexing
    # -------------------------------------------------------------------------

    def __getitem__(self, item):
        """Index into the batch dimensions while preserving tensor semantics."""
        coeffs = self._coeffs[item]
        if coeffs.ndim == 0 or coeffs.shape[-1] != self.space.dim:
            return coeffs
        return self.space.wrap(coeffs)

    # -------------------------------------------------------------------------
    # Basis conversion
    # -------------------------------------------------------------------------

    @cached_property
    def _pointwise(self) -> np.ndarray:
        return _to_pointwise_basis(self.coeffs, self.space)

    def to_pointwise_basis(self) -> np.ndarray:
        """
        Evaluate the components at each sample point.

        Returns
        -------
        ndarray, shape (..., dg.n * components)
            All components at the first point, then at the second, and so on.
        """
        return self._pointwise

    # -------------------------------------------------------------------------
    # Complex accessors
    # -------------------------------------------------------------------------

    @property
    def real(self) -> "Tensor":
        """Return a tensor containing the real part of the coefficients."""
        return self.space.wrap(self.coeffs.real)

    @property
    def imag(self) -> "Tensor":
        """Return a tensor containing the imaginary part of the coefficients."""
        if is_torch(self.coeffs) and not self.coeffs.is_complex():
            return self.space.wrap(namespace(self.coeffs).zeros_like(self.coeffs))
        return self.space.wrap(namespace(self.coeffs).imag(self.coeffs))

    # -------------------------------------------------------------------------
    # Ambient space action
    # -------------------------------------------------------------------------

    def to_ambient(self) -> np.ndarray:
        """Raise the indices with Γ, to act on functions of the ambient coordinates."""
        raise NotImplementedError

    # -------------------------------------------------------------------------
    # Arithmetic
    # -------------------------------------------------------------------------

    def _check_arithmetic_compatibility(
        self, other, require_same_space: bool = True
    ) -> bool:
        """
        Check if `other` is compatible for arithmetic operations.

        Parameters
        ----------
        other : Any
            The object to check compatibility with.
        require_same_space : bool, optional
            If True, requires `other` to be in the exact same tensor space (e.g. for addition).
            If False, only requires `other` to be a Tensor from the same DiffusionGeometry
            instance (e.g. for multiplication). Defaults to True.

        Returns
        -------
        bool
            True if compatible.

        Raises
        ------
        AssertionError
            If operands belong to different DiffusionGeometry instances or have mismatching shapes.
        """
        if not isinstance(other, Tensor):
            return False

        assert (
            self.dg is other.dg
        ), "Operands must belong to the same DiffusionGeometry."
        if require_same_space:
            assert (
                other.space is self.space
            ), f"Operands must belong to the same space: {self.space} vs {other.space}"

        assert compatible_batches(
            self.batch_shape, other.batch_shape
        ), f"Incompatible batch shapes: {self.batch_shape} vs {other.batch_shape}"

        return True

    def _batch_scalars(self, other) -> np.ndarray | None:
        """
        One number per batch element, with an extra axis to broadcast against
        the coefficients. None if other is not numeric or its shape does not fit.
        """
        try:
            scalars = asarray(other, self.coeffs)
        except (TypeError, ValueError, RuntimeError):
            return None
        if not is_torch(scalars) and scalars.dtype.kind not in "fc":
            return None
        if not compatible_batches(self.batch_shape, scalars.shape):
            return None
        return scalars[..., None]

    def _times(self, values: np.ndarray) -> "Tensor":
        """Multiply by one value per point, of shape (..., n), and project back."""
        data = self.to_pointwise_basis().reshape(self.batch_shape + (self.dg.n, -1))
        return self.space.wrap(_from_pointwise_basis(data * values[..., None], self.space))

    def __neg__(self):
        return self.space.wrap(-self.coeffs)

    def __add__(self, other):
        if self._check_arithmetic_compatibility(other, require_same_space=True):
            return self.space.wrap(self.coeffs + other.coeffs)
        return NotImplemented

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        """Subtract a tensor of the same space."""
        return self.__add__(-other)

    def __rsub__(self, other):
        """Reverse subtraction."""
        return self.__neg__().__add__(other)

    def __mul__(self, other):
        """Multiply by a scalar, by one scalar per batch element, or pointwise by a function."""
        if np.isscalar(other):
            return self.space.wrap(other * self.coeffs)
        if _is_function(other):
            self._check_arithmetic_compatibility(other, require_same_space=False)
            return self._times(other.to_pointwise_basis())
        scalars = self._batch_scalars(other)
        return NotImplemented if scalars is None else self.space.wrap(self.coeffs * scalars)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        """Divide by a scalar, by one scalar per batch element, or pointwise by a function."""
        if np.isscalar(other):
            return self.space.wrap(self.coeffs / other)
        if _is_function(other):
            self._check_arithmetic_compatibility(other, require_same_space=False)
            values = other.to_pointwise_basis()
            # Stay finite where the function vanishes.
            return self._times(1 / namespace(values).where(abs(values) < 1e-12, 1e-12, values))
        scalars = self._batch_scalars(other)
        return NotImplemented if scalars is None else self.space.wrap(self.coeffs / scalars)

    def __xor__(self, other):
        """The wedge product with a function or scalar is multiplication."""
        if np.isscalar(other) or _is_function(other):
            return self * other
        return NotImplemented

    def __rxor__(self, other):
        return Tensor.__xor__(self, other)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """
        NumPy evaluates array * tensor as np.multiply(array, tensor). Pass such
        calls on to our operators, so that they return one batched tensor.
        """
        name = {np.add: "add", np.subtract: "sub", np.multiply: "mul", np.divide: "truediv"}.get(ufunc)
        if name is None or method != "__call__" or kwargs:
            return NotImplemented
        left, right = inputs
        if isinstance(left, Tensor):
            return getattr(operator, name)(left, right)
        reflected = getattr(right, f"__r{name}__", None)
        return NotImplemented if reflected is None else reflected(left)

    # -------------------------------------------------------------------------
    # Global and pointwise norms
    # -------------------------------------------------------------------------

    def norm(self) -> float:
        """Compute the L² norm of this tensor."""
        return self.dg.norm(self)

    def pointwise_norm(self) -> np.ndarray:
        """Compute the pointwise norm at each sample point."""
        return self.dg.pointwise_norm(self)

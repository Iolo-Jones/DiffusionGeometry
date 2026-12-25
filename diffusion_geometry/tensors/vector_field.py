"""Vector fields and their space."""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from diffusion_geometry import operators
from diffusion_geometry._array import asarray, contract, is_torch, matmul, namespace

from .function import Function
from .space import BaseTensorSpace
from .tensor import Tensor

if TYPE_CHECKING:
    from diffusion_geometry.core import DiffusionGeometry
    from diffusion_geometry.tensors import Form, Tensor02


class VectorField(Tensor):
    """
    A vector field X ∈ 𝔛(M).

    Vector fields are represented in the basis {φ_i ∇x_j}.
    """

    # -------------------------------------------------------------------------
    # Factory methods
    # -------------------------------------------------------------------------

    @staticmethod
    def _space_on(dg: "DiffusionGeometry") -> "VectorFieldSpace":
        return dg.vector_field_space

    @classmethod
    def from_reconstruction(
        cls, data: np.ndarray, dg: "DiffusionGeometry"
    ) -> "VectorField":
        """
        Create vector field by least-squares fit from ambient space vectors.

        Parameters
        ----------
        data : ndarray
            Ambient space vectors with shape (..., n, dim).
        dg : DiffusionGeometry
            The diffusion geometry instance.
        """
        data = asarray(data, dg.function_basis)
        assert data.ndim >= 2 and data.shape[-2:] == (
            dg.n,
            dg.dim,
        ), f"Vector field data must have trailing shape ({dg.n}, {dg.dim}), got {data.shape}"

        batch_shape = data.shape[:-2]
        data_flat = data.reshape((-1, dg.n * dg.dim))

        # Reconstruct from ambient representation via least-squares fit.
        # Shape: (n * d, n1 * d)
        basis = dg.function_basis[:, :dg.n_coefficients]
        quiver_map = contract("pi,pab->paib", basis, dg.cache.gamma_coords)
        A = quiver_map.reshape(dg.n * dg.dim, dg.n_coefficients * dg.dim)
        if is_torch(A):
            solution = matmul(namespace(A).linalg.pinv(A, rtol=dg.rcond), data_flat.T).T
        else:
            solution = np.linalg.lstsq(A, data_flat.T, rcond=dg.rcond)[0].T

        coeffs = solution.reshape(batch_shape + (dg.n_coefficients * dg.dim,))
        return dg.vector_field_space.wrap(coeffs)

    # -------------------------------------------------------------------------
    # Ambient space action
    # -------------------------------------------------------------------------

    def to_ambient(self) -> np.ndarray:
        """Convert to ambient quiver representation."""
        return self.flat().to_ambient()

    # -------------------------------------------------------------------------
    # Duality
    # -------------------------------------------------------------------------

    def flat(self) -> "Form":
        """Lower index using the metric to get a 1-form."""
        return self.dg.form_space(1).wrap(self._coeffs)

    # -------------------------------------------------------------------------
    # Action
    # -------------------------------------------------------------------------

    @cached_property
    def operator(self) -> "operators.LinearOperator":
        """
        Convert the vector field to a linear operator.

        Returns a LinearOperator that computes the directional derivative
        of functions along this vector field. Only applies to unbatched vector fields.
        """
        assert not self.batch_shape, "Only single vector fields have an operator."

        # Compute the operator conversion as a matrix of shape [n0, n0].
        weak_matrix = contract(
            "ij,ps,pi,pjt,p->st",
            self.coeffs.reshape(self.dg.n_coefficients, self.dg.dim),
            self.dg.function_basis,
            self.dg.function_basis[:, : self.dg.n_coefficients],
            self.dg.cache.gamma_mixed,
            self.dg.measure,
        )

        return operators.LinearOperator(
            domain=self.dg.function_space,
            codomain=self.dg.function_space,
            weak_matrix=weak_matrix,
        )

    def __call__(self, f: "Function") -> "Function":
        """
        Apply the vector field as a directional derivative to a function.

        X(f) = g(X, ∇f)

        Parameters
        ----------
        f : Function
            The function to differentiate.

        Returns
        -------
        Xf : Function
            The directional derivative X(f).
        """
        return self.operator(f)

    def __matmul__(self, f):
        """Shorthand for calling the vector field on a function."""
        if isinstance(f, Function):
            return self.__call__(f)
        return NotImplemented

    # -------------------------------------------------------------------------
    # Differential operators
    # -------------------------------------------------------------------------

    def div(self) -> "Function":
        """Apply the divergence operator div : 𝔛(M) ↦ A."""
        return self.dg.div(self)

    def levi_civita(self) -> "Tensor02":
        """Apply the Levi-Civita connection ∇ : 𝔛(M) ↦ Ω⁰²(M)."""
        return self.dg.levi_civita(self)


class VectorFieldSpace(BaseTensorSpace):
    """
    Space of vector fields 𝔛(M).

    Vector fields have dim components per point, stored as n1 * dim coefficients.
    """

    element = VectorField

    @property
    def degree(self) -> int:
        return 1

    @property
    def component_dim(self) -> int:
        return self.dg.dim

    def components(self, fields) -> np.ndarray:
        """
        Pointwise carré du champ components for vector fields, Γ(dxᵢ, dxⱼ).
        """
        return fields.gamma_coords

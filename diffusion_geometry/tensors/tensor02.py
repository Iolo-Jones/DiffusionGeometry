"""(0,2)-tensors, general and symmetric, and their spaces."""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from diffusion_geometry import operators
from diffusion_geometry._array import contract
from diffusion_geometry.core import gamma_02, gamma_02_sym
from diffusion_geometry.utils.basis_conversions import _to_pointwise_basis
from diffusion_geometry.utils.basis_utils import (
    expand_symmetric_tensor_coeffs,
    symmetrise_tensor_coeffs,
)

from .space import BaseTensorSpace
from .tensor import Tensor
from .vector_field import VectorField

if TYPE_CHECKING:
    from diffusion_geometry.core import DiffusionGeometry


class Tensor02(Tensor):
    """
    A (0,2)-tensor T ∈ Ω⁰²(M).

    (0,2)-tensors are represented as linear combinations of the basis {φ_i dx_j ⊗ dx_k}.
    """

    # -------------------------------------------------------------------------
    # Factory methods
    # -------------------------------------------------------------------------

    @staticmethod
    def _space_on(dg: "DiffusionGeometry") -> "Tensor02Space":
        return dg.tensor02_space

    # -------------------------------------------------------------------------
    # Ambient space action
    # -------------------------------------------------------------------------

    def to_ambient(self) -> np.ndarray:
        """
        Convert this (0,2)-tensor to its ambient-coordinate representation.

        Returns
        -------
        ambient : ndarray, shape (n, d_ambient, d_ambient)
            Ambient-space symmetric or general (0,2)-tensor field.
        """
        assert (
            not self.batch_shape
        ), "to_ambient only supports unbatched Tensor02 objects."

        data = self._pointwise.reshape(self.dg.n, self.dg.dim, self.dg.dim)
        gamma = self.dg.cache.gamma_ambient

        # Raise both covariant indices: T_ij ↦ Γ(x_a, x_i) Γ(x_b, x_j) T_ij
        # Shape: (n, d, d), (n, d, d), (n, d, d) -> (n, d, d)
        return contract("pai,pbj,pij->pab", gamma, gamma, data)

    # -------------------------------------------------------------------------
    # Action
    # -------------------------------------------------------------------------

    def __call__(self, X, Y=None):
        """
        Evaluate the (0,2)-tensor pointwise on a pair of vector fields,
        or treat it as an operator on one vector field.

        Parameters
        ----------
        X, Y : VectorField
            Vector fields on the same DiffusionGeometry.

        Returns
        -------
        ndarray or LinearOperator
            Pointwise function values if Y is provided, otherwise the operator applied to X.
        """

        # --- Operator form: single argument ---
        if Y is None:
            return self.operator(X)

        # --- Bilinear form: two arguments ---
        if not isinstance(X, VectorField) or not isinstance(Y, VectorField):
            raise TypeError("α(X, Y) expects two VectorField arguments.")
        assert (
            Y.dg is self.dg
        ), "Both vector fields must belong to the same DiffusionGeometry instance."
        assert (
            X.batch_shape == Y.batch_shape == self.batch_shape
        ), f"T, X, and Y must share batch_shape; got T: {self.batch_shape}, X: {X.batch_shape}, Y: {Y.batch_shape}."

        dg = self.dg
        n1, d = dg.n_coefficients, dg.dim

        # --- Reshape coefficients ---
        A = self.coeffs.reshape(self.batch_shape + (n1, d, d))  # (..., i, j, j')
        Xc = X.coeffs.reshape(self.batch_shape + (n1, d))  # (..., i1, j1)
        Yc = Y.coeffs.reshape(self.batch_shape + (n1, d))  # (..., i2, j2)

        U = self.dg.function_basis[:, :n1]  # (n, n1)
        Gamma = self.dg.cache.gamma_coords  # (n, d, d)
        # α_abc X_ij Y_IJ φ_a φ_i φ_I Γ(x_b, φ_j) Γ(x_c, x_J)
        # Shape: (..., n1, d, d), (..., n1, d), (..., n1, d), (n, n1), (n, n1), (n, n1), (n, d, d), (n, d, d) -> (..., n)
        result = contract(
            "...abc,...ij,...IJ,pa,pi,pI,pbj,pcJ->...p",
            A,
            Xc,
            Yc,
            U,
            U,
            U,
            Gamma,
            Gamma,
        )

        return self.dg._regularise(result)

    @cached_property
    def operator(self) -> "operators.LinearOperator":
        """
        Return the operator form α^{op}: 𝔛(M) → 𝔛(M), defined by
            ⟨α^{op}(X), Y⟩ = ∫ α(X, Y) dμ.

        For α = ∑ α_{abc} φ_a dx_b ⊗ dx_c, the weak matrix has the entries
            ⟨α^{op}(φ_i ∇x_j), φ_I ∇x_J⟩ = ∫ ∑ α_{abc} φ_a φ_i φ_I Γ(x_b, x_j) Γ(x_c, x_J) dμ
        in row (I, J) and column (i, j).
        """
        assert (
            not self.batch_shape
        ), "Only single (0,2)-tensors have an operator."

        dg = self.dg
        n1, d = dg.n_coefficients, dg.dim
        basis, gamma = dg.function_basis[:, :n1], dg.cache.gamma_coords
        # p: point index, i, j: input vector field, I, J: output vector field
        weak_matrix = contract(
            "abc,pI,pi,pa,pbj,pcJ,p->IJij",
            self.coeffs.reshape(n1, d, d), basis, basis, basis, gamma, gamma, dg.measure,
        ).reshape(n1 * d, n1 * d)
        return operators.LinearOperator(
            domain=dg.vector_field_space,
            codomain=dg.vector_field_space,
            weak_matrix=weak_matrix,
        )

    # -------------------------------------------------------------------------
    # Symmetrisation
    # -------------------------------------------------------------------------

    def symmetrise(self) -> "Tensor02Sym":
        """Return the symmetric part of this (0,2)-tensor."""
        coeffs_sym = symmetrise_tensor_coeffs(self.coeffs, self.dg.dim)
        return self.dg.tensor02sym_space.wrap(coeffs_sym)

    # -------------------------------------------------------------------------
    # Transpose
    # -------------------------------------------------------------------------

    def transpose(self) -> "Tensor02":
        """
        Return the transpose of this (0,2)-tensor.

        The transpose T^T is defined by T^T(X, Y) = T(Y, X).
        In coefficients, (T^T)_{ij} = T_{ji}.
        """
        n1, d = self.dg.n_coefficients, self.dg.dim

        coeffs = self.coeffs.reshape(self.batch_shape + (n1, d, d))
        coeffs_T = coeffs.swapaxes(-1, -2)
        coeffs_flat = coeffs_T.reshape(self.batch_shape + (n1 * d * d,))
        return self.dg.tensor02_space.wrap(coeffs_flat)

    @property
    def T(self) -> "Tensor02":
        """Alias for transpose()."""
        return self.transpose()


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
            _to_pointwise_basis(coeffs, self).reshape(coeffs.shape[:-1] + shape)
            for coeffs in (a_coeffs, b_coeffs)
        )
        return self.dg._regularise(contract("...pjk,pjJ,pkK,...pJK->...p", a, gamma, gamma, b))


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
        coeffs_full = expand_symmetric_tensor_coeffs(self.coeffs, self.dg.dim)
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

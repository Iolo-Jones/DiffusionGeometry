"""Differential k-forms and their spaces."""

from __future__ import annotations

from math import comb
from typing import TYPE_CHECKING

import numpy as np

from diffusion_geometry._array import asarray, contract, eye, indices
from diffusion_geometry.utils.basis_conversions import _from_pointwise_basis
from diffusion_geometry.utils.basis_utils import (
    form_to_ambient_polyvector,
    get_wedge_product_indices,
)

from .space import BaseTensorSpace
from .tensor import Tensor
from .vector_field import VectorField

if TYPE_CHECKING:
    from diffusion_geometry.core import DiffusionGeometry
    from diffusion_geometry.tensors import Tensor02


def _wedge_product(a: "Form", b: "Form") -> "Form":
    """
    Compute wedge product coefficients of two forms.

    α ∧ β : Ωᵏ¹(M) × Ωᵏ²(M) ↦ Ωᵏ¹⁺ᵏ²(M)

    Parameters
    ----------
    a : Form
        A k1-form α.
    b : Form
        A k2-form β.

    Returns
    -------
    out : Form
        The wedge product α ∧ β.
    """
    a._check_arithmetic_compatibility(b, require_same_space=False)
    dg, k = a.dg, a.degree + b.degree
    if k > dg.dim:
        # There are no forms of this degree, so return the zero function.
        return dg.function_space.zeros(np.broadcast_shapes(a.batch_shape, b.batch_shape))

    # (α ∧ β)_K = ∑ sgn(I, J) α_I β_J at each point, over all splits of K into I and J.
    _, left, right, signs = get_wedge_product_indices(dg.dim, a.degree, b.degree)
    terms = a._pointwise[..., indices(left, a.coeffs)] * b._pointwise[..., indices(right, b.coeffs)]
    terms = terms * asarray(signs.copy(), dg.function_basis)
    # The splits of one K are consecutive.
    return dg.form(terms.reshape(terms.shape[:-1] + (comb(dg.dim, k), -1)).sum(-1), k)


def wedge_operator(a: "Form", l: int) -> np.ndarray:
    """
    Matrix of the linear operator β ↦ α ∧ β on l-forms.

    Parameters
    ----------
    a : Form
        A single k-form α.
    l : int
        Degree of β.

    Returns
    -------
    out : ndarray
        One column of coefficients for each basis element β = φ_i dx_J.
        Shape: [n1 * comb(d, k + l), n1 * comb(d, l)]
    """
    space = a.dg.form_space(l)
    return _wedge_product(a, space.wrap(eye(space.dim, a.dg.function_basis))).coeffs.T


def _tensor_product_1_forms(a: "Form", b: "Form") -> "Tensor02":
    """
    Tensor product of two 1-forms.

    (α ⊗ β)_{ij} = α_i β_j at each point.
    """
    assert (
        a.degree == 1 and b.degree == 1
    ), "Tensor product is only defined for 1-forms."
    products = contract("...pi,...pj->...pij", a._pointwise, b._pointwise)
    return a.dg.tensor02(products.reshape(products.shape[:-2] + (-1,)))


class Form(Tensor):
    """
    A differential k-form ω ∈ Ωᵏ(M) for k ≥ 1.

    Forms are represented as linear combinations of the basis {φ_i dx_J}.
    Here J is a multi-index (ordered tuple of indices).
    """

    # -------------------------------------------------------------------------
    # Factory methods
    # -------------------------------------------------------------------------

    @classmethod
    def from_coeffs(
        cls, coeffs: np.ndarray, dg: "DiffusionGeometry", degree: int
    ) -> "Form":
        """
        Create a Form from its spectral expansion coefficients.

        Parameters
        ----------
        coeffs : ndarray
            Coefficients array with trailing shape (n1 ⋅ C(d, k)).
        dg : DiffusionGeometry
            The diffusion geometry instance.
        degree : int
            The degree k of the form.

        Returns
        -------
        Form
            The form object.
        """
        return dg.form_space(degree).wrap(coeffs)

    @classmethod
    def from_pointwise_basis(
        cls, data: np.ndarray, dg: "DiffusionGeometry", degree: int
    ) -> "Form":
        """
        Create a Form from pointwise data.

        Parameters
        ----------
        data : ndarray
            Form data with trailing shape (dg.n, component_dim).
        dg : DiffusionGeometry
            The diffusion geometry instance.
        degree : int
            The degree of the form.
        """
        space = dg.form_space(degree)
        coeffs = _from_pointwise_basis(data, space)
        return space.wrap(coeffs)

    # -------------------------------------------------------------------------
    # Ambient space action
    # -------------------------------------------------------------------------

    def to_ambient(self) -> np.ndarray:
        """
        Convert to ambient polyvector representation.

        We visualise k-forms by considering their action on the ambient coordinate
        vector fields, yielding a skew-symmetric tensor of signed magnitudes.
        """
        assert not self.batch_shape, "to_ambient only supports unbatched Form objects."
        return form_to_ambient_polyvector(self)

    # -------------------------------------------------------------------------
    # Arithmetic
    # -------------------------------------------------------------------------

    def __mul__(self, other):
        """
        Multiplication by a scalar, function, or another 1-form.

        Parameters
        ----------
        other : scalar, Function, or Form
            The object to multiply with.

        Returns
        -------
        Form or Tensor02
            Result of the multiplication.
        """
        # Represents the tensor product of 1-forms if other is a Form.
        if isinstance(other, Form):
            self._check_arithmetic_compatibility(other, require_same_space=False)
            return _tensor_product_1_forms(self, other)

        # Inherits scalar and function multiplication from base class.
        return super().__mul__(other)

    def __xor__(self, other):
        """
        Compute the wedge product α ∧ β.

        Parameters
        ----------
        other : Form
            The form to wedge with.

        Returns
        -------
        Form
            The wedge product α ∧ β.
        """
        if isinstance(other, Form):
            return _wedge_product(self, other)

        return super().__xor__(other)

    # -------------------------------------------------------------------------
    # Duality
    # -------------------------------------------------------------------------

    def sharp(self) -> "VectorField":
        """Dual vector field of a 1-form (musical isomorphism ♯)."""
        assert self.degree == 1, "Sharp can only be applied to 1-forms."
        return self.dg.vector_field_space.wrap(self._coeffs)

    # -------------------------------------------------------------------------
    # Action
    # -------------------------------------------------------------------------

    def __call__(self, X: "VectorField") -> np.ndarray:
        """
        Evaluate the action of a 1-form on a vector field (interior product).

        α(X) = g(α♯, X)

        Parameters
        ----------
        X : VectorField
            The vector field to act on.

        Returns
        -------
        values : ndarray
            Value of α(X) at each point.
            Shape: [..., n]
        """
        if self.degree != 1:
            raise TypeError("Only 1-forms can act on vector fields.")
        if not isinstance(X, VectorField):
            raise TypeError("Expected a VectorField as the argument.")
        assert (
            X.space is self.dg.vector_field_space
        ), "VectorField must live in the canonical vector field space of the same DG."

        return self.dg.g(self, X.flat())

    # -------------------------------------------------------------------------
    # Differential operators
    # -------------------------------------------------------------------------

    def d(self) -> "Form":
        """Apply the exterior derivative d : Ωᵏ(M) ↦ Ωᵏ⁺¹(M)."""
        return self.dg.d(self.degree)(self)

    def codifferential(self) -> "Form":
        """Apply the codifferential operator δ : Ωᵏ(M) ↦ Ωᵏ⁻¹(M)."""
        return self.dg.codifferential(self.degree)(self)

    def up_laplacian(self) -> "Form":
        """Apply the up-Laplacian Δᵤₚ : Ωᵏ(M) ↦ Ωᵏ(M)."""
        return self.dg.up_laplacian(self.degree)(self)

    def down_laplacian(self) -> "Form":
        """Apply the down-Laplacian Δᵈᵒʷⁿ : Ωᵏ(M) ↦ Ωᵏ(M)."""
        return self.dg.down_laplacian(self.degree)(self)

    def laplacian(self) -> "Form":
        """Apply the Hodge Laplacian Δ : Ωᵏ(M) ↦ Ωᵏ(M)."""
        return self.dg.laplacian(self.degree)(self)

    def hodge_decomposition(self):
        """
        Return the Hodge decomposition components of self.

        For a k-form α, returns (exact_potential, coexact_potential, harmonic_part)
        where:
        - α = d(exact_potential) + δ(coexact_potential) + harmonic_part
        """
        k = self.degree
        dg = self.dg

        exact_potential = dg.up_laplacian(k - 1).inverse()(self.codifferential())
        exact_part = exact_potential.d()

        if k < dg.dim:
            coexact_potential = dg.down_laplacian(k + 1).inverse()(self.d())
            coexact_part = coexact_potential.codifferential()
        else:
            coexact_potential = None
            coexact_part = self.space.zeros(self.batch_shape)

        harmonic_part = self - exact_part - coexact_part
        return exact_potential, coexact_potential, harmonic_part


class FormSpace(BaseTensorSpace):
    """
    Space of differential k-forms Ωᵏ(M).

    Forms of degree k have C(dim, k) components per point.
    """

    element = Form

    def __init__(self, dg: "DiffusionGeometry", degree: int) -> None:
        super().__init__(dg)
        assert (
            1 <= degree <= dg.dim
        ), f"Form degree k={degree} must be between 1 and {dg.dim}"
        self._degree = degree

    def __repr__(self) -> str:
        return f"FormSpace(degree={self.degree}, dim={self.dim})"

    @property
    def degree(self) -> int:
        """Degree of the differential forms."""
        return self._degree

    @property
    def component_dim(self) -> int:
        return comb(self.dg.dim, self.degree)

    def components(self, fields) -> np.ndarray:
        """
        Pointwise carré du champ components for k-forms, Γᵏ(x) = (Γ(x; dx_J1, dx_J2)) with J1, J2 in C(d, k).
        """
        return fields.gamma_coords_compound(self.degree)

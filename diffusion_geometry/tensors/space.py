"""The base class of all tensor spaces, with their metric and Gram matrix."""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from diffusion_geometry._array import (
    contract,
    eigh,
    eye,
    is_torch,
    namespace,
    pinv,
    zeros,
)
from diffusion_geometry._blocks import integrate
from diffusion_geometry.utils.basis_conversions import _to_pointwise_basis

if TYPE_CHECKING:
    from diffusion_geometry.core import DiffusionGeometry

    from .direct_sum import DirectSumSpace
    from .tensor import Tensor


class BaseTensorSpace:
    """
    Base descriptor for tensor spaces (coefficient representations) on a :class:`DiffusionGeometry`.

    The inner product is defined as:
    ⟨A, B⟩ = ∫ g(A, B) dμ

    The space is represented by a basis {φ_i ⊗ e_j} where {φ_i} are
    coefficient functions and {e_j} are local basis sections.

    Subclasses include FunctionSpace, VectorFieldSpace, etc. Each defines its
    number of components, their metric Γ and the class of its elements.
    """

    element: type["Tensor"]

    def __init__(self, dg: "DiffusionGeometry") -> None:
        self.dg = dg

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(dim={self.dim})"

    def __eq__(self, other: object) -> bool:
        """Spaces are equal when type, geometry, and degree (if any) match."""
        if type(self) is not type(other):
            return False
        return self.dg == other.dg and self.degree == other.degree

    def __hash__(self) -> int:
        return hash((type(self), self.dg, self.degree))

    def __contains__(self, item) -> bool:
        return getattr(item, "space", None) == self

    # -------------------------------------------------------------------------
    # Properties
    # -------------------------------------------------------------------------

    @property
    def degree(self) -> int | None:
        """Degree k of k-forms, 0 for functions and 1 for vector fields (else ``None``)."""
        return None

    def components(self, fields) -> np.ndarray:
        """
        Pointwise carré du champ components Γ(x) for this space, from which we
        can compute the metric tensor g and the Gram matrix.

        Parameters
        ----------
        fields : DiffusionGeometryCache
            Carré du champ fields of the coordinates, at some or all points.

        Returns
        -------
        (rows, C, C) array
            The pointwise metric tensor mapping coefficients to pointwise inner products.
        """
        raise NotImplementedError(f"{self.__class__.__name__} must define 'components'.")

    @property
    def cdc_components(self) -> np.ndarray:
        """The components at all points. Shape: [n, C, C]"""
        return self.components(self.dg.cache)

    @property
    def component_dim(self) -> int:
        """Number of pointwise components C represented per spatial sample."""
        raise NotImplementedError(f"{self.__class__.__name__} must define 'component_dim'.")

    @property
    def dim(self) -> int:
        """Number of coefficients required to represent an element."""
        return self.dg.n_coefficients * self.component_dim

    # -------------------------------------------------------------------------
    # Direct sum space construction
    # -------------------------------------------------------------------------

    def __add__(self, other: object) -> "DirectSumSpace":
        from .direct_sum import DirectSumSpace

        if not isinstance(other, BaseTensorSpace):
            return NotImplemented
        assert (
            self.dg == other.dg
        ), "Cannot form direct sum of spaces from different DiffusionGeometry instances"
        left = self.spaces if isinstance(self, DirectSumSpace) else (self,)
        right = other.spaces if isinstance(other, DirectSumSpace) else (other,)
        return DirectSumSpace(self.dg, left + right)

    # -------------------------------------------------------------------------
    # Riemannian metric
    # -------------------------------------------------------------------------

    def metric_apply(self, a_coeffs: np.ndarray, b_coeffs: np.ndarray) -> np.ndarray:
        """Pointwise metric g(A, B) of tensors with these coefficients, regularised. Shape: [..., n]"""
        a, b = _to_pointwise_basis(a_coeffs, self), _to_pointwise_basis(b_coeffs, self)
        # p: point index, a, b: tensor component indices
        return self.dg._regularise(contract("...pa,pab,...pb->...p", a, self.cdc_components, b))

    # -------------------------------------------------------------------------
    # Gram matrix and basis
    # -------------------------------------------------------------------------

    @cached_property
    def gram(self) -> np.ndarray:
        """
        Gram matrix of the basis {φ_i e_a}.

        ⟨φ_i e_a, φ_I e_b⟩ = ∫ φ_i φ_I g(e_a, e_b) dμ

        Returns
        -------
        (n1*C, n1*C) array
            Gram matrix.
        """

        def weak(fields):
            u = fields.function_basis[:, : self.dg.n_coefficients]
            # p: point index, i, I: coefficient functions, a, b: tensor components
            return integrate("p,pi,pI,pab->iaIb", fields.measure, u, u, self.components(fields))

        return self.dg._integrate(weak, self.component_dim).reshape(self.dim, self.dim)

    @cached_property
    def _gram_spectrum(self) -> tuple[np.ndarray, np.ndarray]:
        """Eigenvalues and eigenvectors of the Gram matrix with spectral cutoff."""
        evals, evecs = eigh(self.gram)
        keep = evals > self.dg.rcond
        return evals[keep], evecs[:, keep]

    @cached_property
    def gram_inv(self) -> np.ndarray:
        """Moore-Penrose pseudoinverse of the Gram matrix with spectral cutoff."""
        return pinv(self.gram, self.dg.rcond)

    @cached_property
    def orthonormal_basis(self) -> np.ndarray:
        """Orthonormal basis of the spectrally cutoff subspace."""
        evals, evecs = self._gram_spectrum
        if is_torch(evals) and self.gram.requires_grad and len(evals) == self.dim:
            # Cholesky whitening stays differentiable at repeated positive eigenvalues.
            factor = namespace(evals).linalg.cholesky(self.gram)
            return namespace(evals).linalg.solve_triangular(
                factor.mH, eye(self.dim, self.gram), upper=True
            )
        return evecs / namespace(evals).sqrt(evals)

    # -------------------------------------------------------------------------
    # Create elements
    # -------------------------------------------------------------------------

    def wrap(self, coeffs: np.ndarray) -> "Tensor":
        """The tensor with these coefficients, of shape (..., dim)."""
        return self.element(self, coeffs)

    def zeros(self, shape: tuple[int, ...] = ()) -> "Tensor":
        """
        Create an element with all zero coefficients.

        Parameters
        ----------
        shape : tuple of int, optional
            Batch shape for the tensor. Default is () for a single element.

        Returns
        -------
        Tensor
            A tensor element of this space with zero coefficients.
        """
        return self.wrap(zeros(shape + (self.dim,), self.dg.function_basis))

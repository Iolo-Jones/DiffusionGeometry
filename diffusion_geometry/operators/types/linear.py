from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from diffusion_geometry._array import (
    contract,
    eigh,
    eye,
    indices,
    is_complex,
    is_torch,
    matmul,
    namespace,
    on_cpu,
    to_numpy,
    zeros,
)

from .resolvent import ShiftedResolvent

if TYPE_CHECKING:
    from diffusion_geometry.tensors import BaseTensorSpace


class LinearOperator:
    """
    Linear operator L: V ↦ W acting on coefficient spaces.

    Represented by a matrix relative to the bases of V and W.
    - Weak form: B(w, v) = ⟨w, L(v)⟩_W
    - Strong form: Strong matrix L(v)
    """

    # NumPy scalars on the left then leave the product to __rmul__.
    __array_priority__ = 1000

    # -------------------------------------------------------------------------
    # Initialization
    # -------------------------------------------------------------------------

    def __init__(
        self,
        domain: "BaseTensorSpace",
        codomain: "BaseTensorSpace",
        weak_matrix: np.ndarray | None = None,
        strong_matrix: np.ndarray | None = None,
    ):
        self.domain = domain
        self.codomain = codomain
        self._weak = weak_matrix
        self._strong = strong_matrix
        if weak_matrix is None and strong_matrix is None:
            raise ValueError("Provide at least one of weak_matrix or strong_matrix")

    def __repr__(self) -> str:
        return (
            f"LinearOperator(domain={self.domain!r}, codomain={self.codomain!r}, "
            f"shape=({self.codomain.dim}, {self.domain.dim}))"
        )

    # -------------------------------------------------------------------------
    # Properties
    # -------------------------------------------------------------------------

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the operator matrix."""
        return self.codomain.dim, self.domain.dim

    def __array__(self, dtype=None):
        if dtype is None:
            return np.asarray(self.matrix)
        return np.asarray(self.matrix, dtype=dtype)

    @cached_property
    def weak(self) -> np.ndarray:
        """The operator matrix in the weak form (bilinear form) relative to the bases."""
        if self._weak is not None:
            return self._weak
        return matmul(self.codomain.gram, self._strong)

    @cached_property
    def matrix(self) -> np.ndarray:
        """The operator matrix in the strong form relative to the bases."""
        if self._strong is not None:
            return self._strong
        return matmul(self.codomain.gram_inv, self._weak)

    @cached_property
    def adjoint(self) -> "LinearOperator":
        """The adjoint linear operator L* : W ↦ V."""
        return LinearOperator(
            domain=self.codomain,
            codomain=self.domain,
            weak_matrix=self.weak.conj().T,
        )

    @cached_property
    def is_self_adjoint(self) -> bool | None:
        """True if the operator is self-adjoint (L = L*). Only defined for endomorphisms."""
        if self.domain != self.codomain:
            return None
        # Rounding errors are relative to the largest entry, not to each entry. They come
        # from the pointwise fields, which can be less precise than the measure.
        eps = namespace(self.weak).finfo(self.domain.dg.function_basis.dtype).eps
        rounding = 16 * self.domain.dim * eps * abs(self.weak).max()
        defect = abs(self.weak - self.weak.conj().T) - 1e-5 * abs(self.weak)
        return bool(defect.max() <= rounding)

    # -------------------------------------------------------------------------
    # Arithmetic
    # -------------------------------------------------------------------------

    def _check_arithmetic_compatibility(self, other) -> bool:
        if not isinstance(other, LinearOperator):
            return False
        assert (
            self.domain == other.domain and self.codomain == other.codomain
        ), "Operators must share domain and codomain for arithmetic"
        return True

    def __add__(self, other: "LinearOperator") -> "LinearOperator":
        if self._check_arithmetic_compatibility(other):
            return LinearOperator(
                domain=self.domain,
                codomain=self.codomain,
                weak_matrix=self.weak + other.weak,
            )
        return NotImplemented

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other: "LinearOperator") -> "LinearOperator":
        """Generic subtraction: self + (-other)."""
        return self + (-other)

    def __rsub__(self, other):
        if isinstance(other, LinearOperator):
            return other.__sub__(self)
        return NotImplemented

    def __mul__(self, scalar) -> "LinearOperator":
        if np.isscalar(scalar) or getattr(scalar, "shape", None) == ():
            return LinearOperator(
                domain=self.domain,
                codomain=self.codomain,
                weak_matrix=self.weak * scalar,
            )
        return NotImplemented

    def __rmul__(self, scalar) -> "LinearOperator":
        return self.__mul__(scalar)

    def __neg__(self) -> "LinearOperator":
        return (-1) * self

    def __matmul__(self, other: "LinearOperator") -> "LinearOperator":
        """Compose two linear operators (self after other)."""
        if not isinstance(other, LinearOperator):
            return NotImplemented
        assert (
            other.codomain == self.domain
        ), f"Incompatible spaces: {other.codomain!r} -> {self.domain!r}."

        # Compose in weak form to avoid inverting Gram matrices unnecessarily.
        return LinearOperator(
            domain=other.domain,
            codomain=self.codomain,
            weak_matrix=matmul(self.weak, other.matrix),
        )

    # -------------------------------------------------------------------------
    # Spectral Theory
    #
    # The columns of Q are orthonormal trials, QᵀGQ = I, for the directions that
    # the Gram cutoff retains. On these the operator A is the matrix H = Q* M Q,
    # where M is the weak matrix.
    # -------------------------------------------------------------------------

    @cached_property
    def _reduced(self) -> np.ndarray:
        """The matrix H = Q* M Q, exactly Hermitian if the operator is self-adjoint."""
        assert (
            self.domain == self.codomain
        ), "Spectral decomposition is defined only for endomorphisms"
        basis = self.domain.orthonormal_basis
        reduced = matmul(basis.conj().T, matmul(self.weak, basis))
        return (reduced + reduced.conj().T) / 2 if self.is_self_adjoint else reduced

    @cached_property
    def _eigensystem(self) -> tuple[np.ndarray, np.ndarray]:
        """Eigenvalues of H and its eigenvectors, one per column."""
        reduced = self._reduced
        if self.is_self_adjoint:
            return eigh(reduced)

        values, vectors = on_cpu(namespace(reduced).linalg.eig, reduced)
        if is_complex(values):
            # Rounding gives repeated real eigenvalues small imaginary parts.
            rounding = 100 * namespace(values).finfo(values.dtype).eps * abs(values).max()
            values = values if (abs(values.imag) > rounding).any() else values.real
        # Conjugate pairs have equal |λ|, so their imaginary parts decide the order.
        keys = (values.imag, values.real, abs(values)) if is_complex(values) else (values,)
        order = indices(np.lexsort([to_numpy(key) for key in keys]), values)
        return values[order], vectors[:, order]

    def _from_reduced(self, reduced) -> "LinearOperator":
        """The operator Q H Q* G that acts by the given H on the retained directions."""
        basis, gram = self.domain.orthonormal_basis, self.domain.gram
        matrix = contract("ik,kl,jl,jm->im", basis, reduced, basis.conj(), gram)
        return LinearOperator(self.domain, self.codomain, strong_matrix=matrix)

    def _spectral_function(self, function) -> "LinearOperator":
        """
        The operator f(A) = V f(Λ) V⁻¹ for the eigenvalues Λ and eigenvectors V of A.

        If A is real then its eigenvalues come in conjugate pairs. We only use
        functions with f(λ̄) = f̄(λ), so that f(A) is real too.
        """
        values, vectors = self._eigensystem
        if self.is_self_adjoint:
            inverse = vectors.conj().T
        else:
            inverse = namespace(vectors).linalg.inv(vectors)
        matrix = matmul(vectors * function(values), inverse)
        return self._from_reduced(matrix if is_complex(self._reduced) else matrix.real)

    def spectrum(self, *, eigvals_only: bool = False):
        """
        Solve Mx = λGx for the weak matrix M and Gram matrix G.

        The Gram cutoff first removes directions of nearly zero length.
        For just the lowest modes of a large sparse operator, see
        shifted_resolvent.

        Parameters
        ----------
        eigvals_only : bool, optional
            Omit the eigenvectors if True.

        Returns
        -------
        eigenvalues : ndarray
            Shape (k,). Sorted in increasing order, or by |λ| if some are complex.
        eigenvectors : Tensor, optional
            A batch of k modes in the original domain, one per eigenvalue.
        """
        eigenvalues, vectors = self._eigensystem
        if eigvals_only:
            return eigenvalues
        # Tensor batches store the coefficient index last, so each mode becomes a row.
        modes = matmul(self.domain.orthonormal_basis, vectors).T
        return eigenvalues, self.domain.wrap(modes if is_torch(modes) else np.real_if_close(modes))

    def shifted_resolvent(self, *, shift: float) -> ShiftedResolvent:
        """
        Prepare repeated solves of (A + θI)u = f for this self-adjoint operator A.

        For a Laplacian, constants have zero energy. Adding θ > 0 makes the
        solve unique even on constants. Their solution is simply f / θ.

        Parameters
        ----------
        shift : float
            Positive θ added to each eigenvalue of A. The sums must be positive.

        Returns
        -------
        ShiftedResolvent
            Call it on a tensor f to obtain u, or use its spectrum method
            to find the lowest modes of A with the same factorisation.
        """
        return ShiftedResolvent(self, shift)

    def harmonic_projection(self, *, tol: float) -> "LinearOperator":
        """
        Keep the modes with eigenvalue |λ| ≤ tol of a self-adjoint operator.

        Parameters
        ----------
        tol : float
            Absolute threshold, chosen in a gap above the near-zero cluster.
            Without a gap, the estimated harmonic dimension may be unstable.

        Returns
        -------
        LinearOperator
            Orthogonal projection in the domain metric. For example, if
            constants are the only modes retained by tol, applying this
            operator gives the weighted mean.
        """
        if not self.is_self_adjoint:
            raise ValueError("The harmonic projection requires a self-adjoint operator.")
        if not 0 <= tol < np.inf:
            raise ValueError("tol must be finite and nonnegative.")
        return self._spectral_function(lambda values: abs(values) <= tol)

    def heat_flow(self, time: float) -> "LinearOperator":
        """
        Evolve a field by the heat equation ∂ₜu = −Au for a self-adjoint operator A.

        Parameters
        ----------
        time : float
            Elapsed time t ≥ 0. A mode with eigenvalue λ decays by exp(−tλ).

        Returns
        -------
        LinearOperator
            Heat evolution on the retained space. At t = 0 this projects
            onto that space.
        """
        if not self.is_self_adjoint:
            raise ValueError("The heat flow requires a self-adjoint operator.")
        if not 0 <= time < np.inf:
            raise ValueError("time must be finite and nonnegative.")
        if is_torch(self._reduced) and self._reduced.requires_grad:
            # exp(−tH) is smooth even where individual eigenvectors of H are undefined.
            heat = namespace(self._reduced).linalg.matrix_exp(-time * self._reduced)
            return self._from_reduced(heat)
        return self._spectral_function(lambda values: namespace(values).exp(-time * values))

    def inverse(self, *, rcond: float | None = None) -> "LinearOperator":
        """
        Pseudo-inverse, which sends modes with eigenvalue |λ| ≤ rcond to zero.

        By default rcond is the Gram cutoff of the geometry.
        """
        cutoff = self.domain.dg.rcond if rcond is None else rcond

        def reciprocal(values):
            keep = abs(values) > cutoff
            return keep / namespace(values).where(keep, values, 1)

        return self._spectral_function(reciprocal)

    # -------------------------------------------------------------------------
    # Application
    # -------------------------------------------------------------------------

    def __call__(self, tensor_obj):
        """
        Apply the operator to a tensor object.

        Parameters
        ----------
        tensor_obj : Tensor
            The tensor to act on. Must belong to the operator's domain.

        Returns
        -------
        Tensor
            The resulting tensor in the operator's codomain.
        """
        if not hasattr(tensor_obj, "space"):
            raise TypeError(
                f"Expected a tensor-like object with a 'space' attribute, "
                f"got {type(tensor_obj).__name__}"
            )
        assert (
            tensor_obj.space == self.domain
        ), f"Input tensor belongs to {tensor_obj.space}, expected {self.domain}."

        return self.codomain.wrap(matmul(tensor_obj.coeffs, self.matrix.T))


def zero(
    domain: "BaseTensorSpace", codomain: "BaseTensorSpace | None" = None
) -> LinearOperator:
    """Return the zero operator from ``domain`` to ``codomain``, by default ``domain``."""
    codomain = domain if codomain is None else codomain
    weak = zeros((codomain.dim, domain.dim), domain.dg.function_basis)
    return LinearOperator(domain, codomain, weak_matrix=weak)


def identity(space: "BaseTensorSpace") -> LinearOperator:
    """Return the identity operator on ``space``."""
    return LinearOperator(space, space, strong_matrix=eye(space.dim, space.dg.function_basis))

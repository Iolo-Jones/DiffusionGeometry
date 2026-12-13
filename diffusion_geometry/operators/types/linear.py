from functools import cached_property
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np
from opt_einsum import contract

from .resolvent import ShiftedResolvent, _CheckedEnergy
from diffusion_geometry.utils.batch_utils import (
    _flatten_batch_dims,
    _restore_batch_dims,
)


if TYPE_CHECKING:
    from diffusion_geometry.tensors import BaseTensorSpace


class LinearOperator:
    """
    Linear operator L: V ↦ W acting on coefficient spaces.

    Represented by a matrix relative to the bases of V and W.
    - Weak form: B(w, v) = ⟨w, L(v)⟩_W
    - Strong form: Strong matrix L(v)
    """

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
        return self.matrix.shape

    def __array__(self, dtype=None):
        if dtype is None:
            return np.asarray(self.matrix)
        return np.asarray(self.matrix, dtype=dtype)

    @cached_property
    def weak(self) -> np.ndarray:
        """The operator matrix in the weak form (bilinear form) relative to the bases."""
        if self._weak is not None:
            return self._weak
        return contract("ij,jk->ik", self.codomain.gram, self._strong)

    @cached_property
    def matrix(self) -> np.ndarray:
        """The operator matrix in the strong form relative to the bases."""
        if self._strong is not None:
            return self._strong
        return contract("ij,jk->ik", self.codomain.gram_inv, self._weak)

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
        return np.allclose(self.weak, self.weak.conj().T, atol=1e-12)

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
        if np.isscalar(scalar) or (
            isinstance(scalar, np.ndarray) and scalar.shape == ()
        ):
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
            weak_matrix=contract("ij,jk->ik", self.weak, other.matrix),
        )

    # -------------------------------------------------------------------------
    # Spectral Theory
    # -------------------------------------------------------------------------

    def _spectral_decomposition(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute the eigenvalues and eigenvector coordinates in the orthonormal basis.

        Returns:
            eigvals: (K,) array of eigenvalues.
            eigvecs_coords: (K, K) matrix where columns are eigenvectors in the
                orthonormal basis coordinates.
        """
        assert (
            self.domain == self.codomain
        ), "Spectral decomposition is defined only for endomorphisms"

        # Use the truncated orthonormal basis of the domain to ensure numerical
        # stability and exploit self-adjointness.
        basis = self.domain.orthonormal_basis  # (N, K)
        if basis.size == 0:
            return np.zeros(0, dtype=self.matrix.dtype), np.zeros(
                (0, 0), dtype=self.matrix.dtype
            )

        # Restricted operator in the orthonormal basis: A = Φ* W Φ
        # where Φ is the orthonormal basis and W is the weak matrix.
        # Shape: (K, N) @ (N, N) @ (N, K) -> (K, K)
        weak_conjugated = contract("nk,nm,ml->kl", basis.conj(), self.weak, basis)

        if self.is_self_adjoint:
            eigvals, eigvecs_coords = np.linalg.eigh(weak_conjugated)
        else:
            eigvals, eigvecs_coords = np.linalg.eig(weak_conjugated)

        # Sort eigenvalues and eigenvectors
        if eigvals.ndim == 1 and eigvals.size:
            if np.iscomplexobj(eigvals):
                magnitudes = np.abs(eigvals)
                order = np.lexsort((eigvals.imag, eigvals.real, magnitudes))
            else:
                order = np.argsort(eigvals)
            eigvals = eigvals[order]
            eigvecs_coords = eigvecs_coords[:, order]

        return np.real_if_close(eigvals), eigvecs_coords

    @cached_property
    def _energy_modes(self):
        """Full checked eigensystem and its Gram-weighted analysis matrix."""
        energy = _CheckedEnergy(self)
        values, vectors = energy._full_spectrum()
        modes = energy.basis @ vectors
        # Roundoff in a zero eigenvalue should never amplify heat.
        return np.maximum(values, 0), modes, (energy.gram @ modes).conj().T

    def _spectral_action(self, parameter, name, response):
        if (isinstance(parameter, bool) or not isinstance(parameter, Real)
                or not np.isfinite(parameter) or parameter < 0):
            raise ValueError(f"{name} must be finite and nonnegative.")
        values, modes, analysis = self._energy_modes
        matrix = (modes * response(values)) @ analysis
        return LinearOperator(self.domain, self.domain, strong_matrix=matrix)

    def harmonic_projection(self, *, tol: float) -> "LinearOperator":
        """Project onto retained modes with eigenvalue at most tol.

        Choose this absolute tolerance in a spectral gap above the near-zero
        cluster. Without a gap the chosen dimension can be unstable and need
        not count harmonic forms. This uses the full dense spectrum of the
        checked nonnegative energy, independently of the Gram cutoff.
        """
        return self._spectral_action(tol, "tol", lambda values: values <= tol)

    def heat_flow(self, time: float) -> "LinearOperator":
        """Return exp(-time A) for a nonnegative weak energy A.

        The full retained spectrum is computed densely and shared with
        harmonic_projection. At time zero this is the Gram-orthogonal
        projection onto the retained space. Time is finite and nonnegative.
        """
        return self._spectral_action(time, "time", lambda values: np.exp(-values * time))

    def shifted_resolvent(self, *, shift: float) -> ShiftedResolvent:
        """Factor a nonnegative weak energy once for repeated shifted solves.

        Apply the result to tensors from this operator's domain. Directions
        below the Gram cutoff are projected out. Sparse weak matrices require
        a diagonal mass matrix.
        """
        return ShiftedResolvent(self, shift)

    def spectrum(
        self, *, eigvals_only: bool = False, method="direct", k=None,
        shift=None, return_info=False,
    ):
        """
        Compute the spectrum of the operator if it is an endomorphism.

        Parameters
        ----------
        eigvals_only : bool, optional
            If True, omit the eigenvectors. Default is False.
        method : {"direct", "shift_invert"}
            Direct retains the general projected calculation. Shift-invert
            requires a nonnegative Hermitian weak energy that annihilates
            the Gram kernel. Tiny or nearly full solves use dense eigh.
        k : int, optional
            Number of lowest shift-invert modes. Defaults to all retained modes.
        shift : float
            Positive shift required for shift-invert. Removed from the results.
        return_info : bool
            For shift-invert, append rank, solver and residual diagnostics.

        Returns
        -------
        eigvals : ndarray
            The eigenvalues.
        eigenvectors : Tensor, optional
            A batched tensor object containing the eigenvectors as its batch.
        """
        if method == "shift_invert":
            return self.shifted_resolvent(shift=shift).spectrum(
                k=k, eigvals_only=eigvals_only, return_info=return_info
            )
        if method != "direct":
            raise ValueError("Expected method='direct' or method='shift_invert'.")
        if shift is not None or k is not None or return_info:
            raise ValueError("shift, k and return_info require method='shift_invert'.")
        eigvals, eigvecs_coords = self._spectral_decomposition()

        if eigvals_only:
            return eigvals

        if eigvals.size == 0:
            coeff_dim = self.domain.gram.shape[0]
            empty = np.zeros((0, coeff_dim), dtype=self.matrix.dtype)
            return eigvals, self.domain.wrap(empty)

        # Project coordinates back to the full coefficient space: V = Φ @ eigvecs_coords
        # Shape: (N, K) @ (K, K) -> (N, K)
        eigenvectors = contract("ik,kj->ij", self.domain.orthonormal_basis, eigvecs_coords)
        eigenvectors = np.real_if_close(eigenvectors.T)
        return eigvals, self.domain.wrap(eigenvectors)

    def inverse(self, *, rcond: float | None = None) -> "LinearOperator":
        """Return the spectral pseudo-inverse of the operator."""
        eigvals, eigvecs_coords = self._spectral_decomposition()

        if eigvals.size == 0:
            return LinearOperator(
                domain=self.domain,
                codomain=self.codomain,
                strong_matrix=np.zeros_like(self.matrix),
            )

        if rcond is None:
            rcond = getattr(self.domain.dg, "rcond", 0.0)

        mask = np.abs(eigvals) > rcond
        if not np.any(mask):
            return LinearOperator(
                domain=self.domain,
                codomain=self.codomain,
                strong_matrix=np.zeros_like(self.matrix),
            )

        # Compute pseudo-inverse in the orthonormal basis coordinates
        # Case 1: Self-adjoint (orthonormal eigvecs) -> A⁻¹ = Σ λᵢ⁻¹ vᵢ vᵢ*
        if self.is_self_adjoint:
            eigvecs_kept = eigvecs_coords[:, mask]  # (K, K_kept)
            inv_vals = 1.0 / eigvals[mask]  # (K_kept,)
            # (K, K_kept) * (K_kept,) @ (K_kept, K) -> (K, K)
            inv_coords = contract(
                "ik,jk,k->ij",
                eigvecs_kept,
                eigvecs_kept.conj(),
                inv_vals,
            )
        # Case 2: Non-self-adjoint -> A⁻¹ = V Λ⁻¹ V⁻¹
        else:
            inv_vals = np.zeros_like(eigvals)
            inv_vals[mask] = 1.0 / eigvals[mask]
            # V Λ⁻¹ (K, K)
            weighted = eigvecs_coords * inv_vals
            # Matrix V⁻¹ via solving V* X = I
            eigvecs_inv = np.linalg.solve(
                eigvecs_coords.T, np.eye(eigvecs_coords.shape[0])
            ).T
            inv_coords = contract("ij,jk->ik", weighted, eigvecs_inv)

        # Lift the inverse back to the original coefficient space:
        # L⁻¹ = Φ @ inv_coords @ Φ* @ G
        # Shape: (N, K) @ (K, K) @ (K, N) @ (N, N) -> (N, N)
        basis = self.domain.orthonormal_basis
        right_lift = contract("ik,ij->kj", basis.conj(), self.domain.gram)
        strong_inverse = contract("ik,kl,lj->ij", basis, inv_coords, right_lift)
        strong_inverse = np.real_if_close(strong_inverse)

        return LinearOperator(
            domain=self.domain,
            codomain=self.codomain,
            strong_matrix=strong_inverse,
        )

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

        coeffs_flat, batch_shape = _flatten_batch_dims(tensor_obj.coeffs)
        result_flat = contract("bi,oi->bo", coeffs_flat, self.matrix)
        result = _restore_batch_dims(result_flat, batch_shape)
        return self.codomain.wrap(result)


def zero(
    domain: "BaseTensorSpace",
    codomain: "BaseTensorSpace" = None,
    *,
    dtype=None,
) -> LinearOperator:
    """Return the zero operator from ``domain`` to ``codomain``."""

    if codomain is None:
        codomain = domain
    if dtype is None:
        dtype = np.result_type(domain.gram.dtype, codomain.gram.dtype)

    weak_matrix = np.zeros(
        (codomain.dim, domain.dim), dtype=dtype
    )
    return LinearOperator(domain=domain, codomain=codomain, weak_matrix=weak_matrix)


def identity(
    space: "BaseTensorSpace",
    *,
    dtype=None,
) -> LinearOperator:
    """Return the identity operator on ``space``."""

    if dtype is None:
        dtype = space.gram.dtype

    strong_matrix = np.eye(space.dim, dtype=dtype)
    return LinearOperator(domain=space, codomain=space, strong_matrix=strong_matrix)


id = identity

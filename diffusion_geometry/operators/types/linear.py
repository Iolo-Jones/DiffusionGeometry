from functools import cached_property
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np
from opt_einsum import contract

from diffusion_geometry._array import (
    eigh,
    eye,
    is_torch,
    namespace,
    on_cpu,
    promote_for_signal,
)
from diffusion_geometry.utils.batch_utils import (
    _flatten_batch_dims,
    _restore_batch_dims,
)

from .resolvent import ShiftedResolvent, _CheckedEnergy, _max_abs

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
        # Rounding errors are relative to the largest entry, not to each entry.
        eps = namespace(self.weak).finfo(self.domain.gram.dtype).eps
        rounding = 16 * len(self.weak) * eps * _max_abs(self.weak).item()
        return namespace(self.weak).allclose(self.weak, self.weak.conj().T, atol=rounding)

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
        # Restrict the weak matrix to the retained orthonormal trials.
        reduced = basis.conj().T @ self.weak @ basis
        if self.is_self_adjoint:
            return eigh(reduced)

        values, vectors = on_cpu(namespace(reduced).linalg.eig, reduced)
        if is_torch(values):
            order = values.abs().argsort()
            return values[order], vectors[:, order]
        if np.iscomplexobj(values):
            order = np.lexsort((values.imag, values.real, abs(values)))
        else:
            order = np.argsort(values)
        return np.real_if_close(values[order]), vectors[:, order]

    def shifted_resolvent(self, *, shift: float) -> ShiftedResolvent:
        """
        Prepare repeated solves of (A + θI)u = f for this operator A.

        For a Laplacian, constants have zero energy. Adding θ > 0 makes the
        solve unique even on constants. Their solution is simply f / θ.

        Parameters
        ----------
        shift : float
            Positive θ added to each retained eigenvalue of A.

        Returns
        -------
        ShiftedResolvent
            Call it on a tensor f to obtain u, or use its spectrum method
            to recover low modes of A with the same factorisation.
        """
        return ShiftedResolvent(self, shift)

    def spectrum(
        self,
        *,
        eigvals_only: bool = False,
        method="direct",
        k=None,
        shift=None,
        return_info=False,
    ):
        """
        Solve Mx = λGx on the retained trials of a single tensor space.

        M is the weak matrix and G is the Gram matrix. The Gram cutoff
        selects the trial space before either eigensolver runs.

        Parameters
        ----------
        eigvals_only : bool, optional
            Omit the eigenvectors if True.
        method : {"direct", "shift_invert"}
            "direct" computes the full projected spectrum (default).
            "shift_invert" targets low modes of a nonnegative self-adjoint
            operator. Coefficients representing the zero field must also
            have zero energy. Sparse input requires diagonal G.
        k : int, optional
            Number of lowest modes for shift-invert. Defaults to all retained
            modes. Requesting all or all but one uses a dense solve.
            Torch always diagonalises the reduced matrix on the input device.
        shift : float, optional
            Required for shift-invert. Positive θ maps λ to 1/(λ + θ),
            so the lowest modes become the largest. We undo this change
            before returning λ.
        return_info : bool, optional
            Append diagnostics for shift-invert. Default is False.

        Returns
        -------
        eigenvalues : ndarray
            Shape (k,). Real values are sorted in increasing order.
        eigenvectors : Tensor, optional
            A batch of k modes in the original domain, one per eigenvalue.
        info : dict, optional
            Solver, shift, Gram cutoff, numerical and retained ranks, and
            the largest entry in magnitude of M on the numerical null basis.
            Each mode has a full residual ‖Mx − λGx‖ and a projected residual
            ‖Q*(Mx − λGx)‖, where Q contains the retained orthonormal trials.
        """
        if method == "shift_invert":
            resolvent = self.shifted_resolvent(shift=shift)
            return resolvent.spectrum(k=k, eigvals_only=eigvals_only, return_info=return_info)
        if method != "direct":
            raise ValueError("Expected method='direct' or method='shift_invert'.")
        if shift is not None or k is not None or return_info:
            raise ValueError("shift, k and return_info require method='shift_invert'.")

        eigenvalues, coordinates = self._spectral_decomposition()
        if eigvals_only:
            return eigenvalues

        # Lift each column from orthonormal coordinates. Tensor batches
        # store the coefficient index last, so each mode becomes a row.
        basis = self.domain.orthonormal_basis
        if is_torch(basis):
            return eigenvalues, self.domain.wrap((basis.to(coordinates.dtype) @ coordinates).T)
        modes = basis @ coordinates
        return eigenvalues, self.domain.wrap(np.real_if_close(modes.T))

    @cached_property
    def _checked_energy(self):
        return _CheckedEnergy(self)

    @cached_property
    def _energy_modes(self):
        """Share one full dense eigendecomposition across times and tolerances."""
        energy = self._checked_energy
        eigenvalues, coordinates = energy._full_spectrum()
        modes = energy.basis @ coordinates
        # For modes V orthonormal in G, the amplitudes of f are V*Gf.
        amplitudes = (energy.gram @ modes).conj().T
        # Roundoff in a zero eigenvalue should never amplify heat.
        if is_torch(eigenvalues):
            return eigenvalues.clamp_min(0), modes, amplitudes
        return np.maximum(eigenvalues, 0), modes, amplitudes

    @staticmethod
    def _check_parameter(parameter, name):
        if isinstance(parameter, bool) or not isinstance(parameter, Real):
            raise ValueError(f"{name} must be a real number.")
        if not np.isfinite(parameter) or parameter < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")

    def _spectral_action(self, response):
        eigenvalues, modes, amplitudes = self._energy_modes
        matrix = (modes * response(eigenvalues)) @ amplitudes
        return LinearOperator(self.domain, self.domain, strong_matrix=matrix)

    def harmonic_projection(self, *, tol: float) -> "LinearOperator":
        """
        Keep the modes with energy eigenvalue λ ≤ tol.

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
            operator gives the weighted mean. Uses the full dense spectrum.
        """
        self._check_parameter(tol, "tol")
        return self._spectral_action(lambda values: values <= tol)

    def heat_flow(self, time: float) -> "LinearOperator":
        """
        Evolve a field by the heat equation ∂ₜu = −Au.

        Parameters
        ----------
        time : float
            Elapsed time t ≥ 0. A mode with eigenvalue λ decays by exp(−tλ).

        Returns
        -------
        LinearOperator
            Heat evolution on the retained space. At t = 0 this projects
            onto that space. Trainable torch operators use the matrix
            exponential. Fixed operators reuse their spectral decomposition.
        """
        self._check_parameter(time, "time")
        energy = self._checked_energy
        if is_torch(energy.reduced) and energy.reduced.requires_grad:
            # exp(−tH) is smooth even where individual eigenvectors of H
            # are undefined. Restrict with Q*G and lift back with Q.
            q = energy.basis
            heat = namespace(q).linalg.matrix_exp(-time * energy.reduced)
            matrix = q @ heat @ (q.mH @ energy.gram)
            return LinearOperator(self.domain, self.domain, strong_matrix=matrix)
        return self._spectral_action(lambda values: namespace(values).exp(-values * time))

    def inverse(self, *, rcond: float | None = None) -> "LinearOperator":
        """Return the spectral pseudo-inverse of the operator."""
        eigvals, eigvecs_coords = self._spectral_decomposition()

        if not len(eigvals):
            return LinearOperator(
                domain=self.domain,
                codomain=self.codomain,
                strong_matrix=namespace(self.matrix).zeros_like(self.matrix),
            )

        if rcond is None:
            rcond = getattr(self.domain.dg, "rcond", 0.0)

        mask = abs(eigvals) > rcond
        if not mask.any():
            return LinearOperator(
                domain=self.domain,
                codomain=self.codomain,
                strong_matrix=namespace(self.matrix).zeros_like(self.matrix),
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
            inv_vals = namespace(eigvals).zeros_like(eigvals)
            inv_vals[mask] = 1.0 / eigvals[mask]
            # V Λ⁻¹ (K, K)
            weighted = eigvecs_coords * inv_vals
            # Matrix V⁻¹ via solving V* X = I
            eigvecs_inv = namespace(eigvals).linalg.solve(
                eigvecs_coords.T, eye(len(eigvals), eigvals)
            ).T
            inv_coords = contract("ij,jk->ik", weighted, eigvecs_inv)

        # Lift the inverse back to the original coefficient space:
        # L⁻¹ = Φ @ inv_coords @ Φ* @ G
        # Shape: (N, K) @ (K, K) @ (K, N) @ (N, N) -> (N, N)
        basis = self.domain.orthonormal_basis
        right_lift = contract("ik,ij->kj", basis.conj(), self.domain.gram)
        if is_torch(basis):
            # The solver for non-symmetric matrices returns complex eigenvectors.
            basis, right_lift = basis.to(inv_coords.dtype), right_lift.to(inv_coords.dtype)
        strong_inverse = contract("ik,kl,lj->ij", basis, inv_coords, right_lift)
        if not is_torch(strong_inverse):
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
        matrix = promote_for_signal(self.matrix, coeffs_flat)
        result_flat = contract("bi,oi->bo", coeffs_flat, matrix)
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
    if is_torch(domain.dg.function_basis):
        weak = domain.dg.function_basis.new_zeros((codomain.dim, domain.dim), dtype=dtype)
        return LinearOperator(domain, codomain, weak_matrix=weak)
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

    if is_torch(space.dg.function_basis):
        strong_matrix = eye(space.dim, space.dg.function_basis).to(dtype)
    else:
        strong_matrix = np.eye(space.dim, dtype=dtype)
    return LinearOperator(domain=space, codomain=space, strong_matrix=strong_matrix)


id = identity

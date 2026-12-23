"""Low modes of a weak Laplacian.

For trial fields φᵢ, the Gram matrix Gᵢⱼ = ⟨φᵢ, φⱼ⟩ measures length and
Mᵢⱼ = ⟨φᵢ, Aφⱼ⟩ measures energy. The eigenproblem is Mx = λGx.

A constant function can have zero energy but positive length. Shifting
A by θ > 0 makes this mode accessible to an inverse solve. A redundant
combination of trials has zero length and must be removed first.
"""

from functools import partial
from numbers import Integral, Real

import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as sparse_linalg

from diffusion_geometry._array import (
    asarray,
    eigh,
    eye,
    is_complex,
    is_torch,
    namespace,
    promote_for_signal,
)


def _max_abs(matrix):
    if is_torch(matrix):
        return matrix.abs().amax() if matrix.numel() else matrix.new_zeros(())
    entries = matrix.data if sparse.issparse(matrix) else matrix
    return np.max(np.abs(entries), initial=0)


def _hermitian(matrix, n, name):
    """Remove roundoff asymmetry only after checking the supplied form."""
    if matrix.shape != (n, n):
        raise ValueError(f"{name} must be of shape ({n}, {n}).")
    scale = _max_abs(matrix)
    tolerance = 16 * n * namespace(matrix).finfo(matrix.real.dtype).eps * scale
    if not namespace(matrix).isfinite(scale) or _max_abs(matrix - matrix.conj().T) > tolerance:
        raise ValueError(f"{name} must be finite and Hermitian.")
    return (matrix + matrix.conj().T) * 0.5


def _orthonormal_trials(gram, energy, cutoff):
    """Return a basis Q with Q*GQ = I, the original rank and the null defect."""
    if sparse.issparse(gram):
        # Vertex indicators are already orthogonal for diagonal vertex masses.
        lengths_squared = gram.diagonal().real
        if _max_abs(gram - sparse.diags(lengths_squared)) > 0:
            raise ValueError("Sparse shift-invert requires a diagonal Gram matrix.")
        directions = sparse.eye(len(lengths_squared), format="csc")
    else:
        lengths_squared, directions = eigh(gram)

    roundoff = len(lengths_squared) * namespace(gram).finfo(lengths_squared.dtype).eps
    zero = roundoff * _max_abs(lengths_squared)
    if (lengths_squared < -zero).any():
        raise ValueError("Gram matrix must be positive semidefinite.")

    # If φ₁ = φ₂, adding (1, -1) changes the coefficients but leaves the
    # field unchanged. Its energy must agree too, i.e. ker G ⊆ ker M.
    null = lengths_squared <= zero
    null_defect = _max_abs(energy @ directions[:, null]) if null.any() else 0.0
    if null_defect > 32 * roundoff * _max_abs(energy):
        raise ValueError(
            "Two coefficient representatives of the same field give different energies. "
            "Use spectrum(method='direct') for a projected calculation."
        )

    # The user's cutoff may discard additional directions of positive length.
    keep = lengths_squared > max(zero, cutoff)
    basis = directions[:, keep]
    inverse_lengths = 1 / namespace(gram).sqrt(lengths_squared[keep])
    if sparse.issparse(basis):
        basis = basis @ sparse.diags(inverse_lengths)
    else:
        basis = basis * inverse_lengths
    return basis, (~null).sum(), null_defect


def _check_nonnegative(energy):
    """Check M ≥ 0 before a positive shift can mask a negative eigenvalue."""
    n = energy.shape[0]
    scale = _max_abs(energy)
    if scale == 0:
        return
    tolerance = 32 * n * namespace(energy).finfo(energy.real.dtype).eps * scale
    if is_torch(energy):
        if namespace(energy).linalg.eigvalsh(energy)[0] < -tolerance:
            raise ValueError("Weak energy must be positive semidefinite.")
        return
    if sparse.issparse(energy):
        # A common graph case: the diagonal dominates all off-diagonal terms.
        row_sums = np.asarray(abs(energy).sum(axis=1)).ravel()
        if np.all(2 * energy.diagonal().real + tolerance >= row_sums):
            return
        if n > 2:
            try:
                smallest = sparse_linalg.eigsh(
                    energy, k=1, which="SA", return_eigenvectors=False
                )[0]
            except sparse_linalg.ArpackNoConvergence as error:
                raise RuntimeError("Could not verify nonnegative weak energy.") from error
            if smallest < -tolerance:
                raise ValueError("Weak energy must be positive semidefinite.")
            return
        energy = energy.toarray()

    # Allow genuine zero modes. This perturbation is used only for the check.
    try:
        linalg.cholesky(energy + tolerance * np.eye(n))
    except np.linalg.LinAlgError as error:
        raise ValueError("Weak energy must be positive semidefinite.") from error


class _CheckedEnergy:
    """Express the weak energy in an orthonormal basis of retained trials."""

    def __init__(self, operator):
        if operator.domain != operator.codomain:
            raise ValueError("A spectral action requires an endomorphism.")
        self.space = operator.domain
        self.cutoff = self.space.dg.rcond
        if not np.isfinite(self.cutoff) or self.cutoff < 0:
            raise ValueError("Gram cutoff must be finite and nonnegative.")

        gram, energy = self.space.gram, operator.weak
        if not is_torch(gram):
            dtype = np.result_type(gram.dtype, energy.dtype, float)
            use_sparse = sparse.issparse(gram) or sparse.issparse(energy)
            as_matrix = sparse.csc_matrix if use_sparse else np.asarray
            gram, energy = as_matrix(gram, dtype=dtype), as_matrix(energy, dtype=dtype)
        n = self.space.dim
        self.gram = _hermitian(gram, n, "Gram matrix")
        self.weak = _hermitian(energy, n, "Weak energy")
        self.basis, self.rank, self.null_defect = _orthonormal_trials(
            self.gram, self.weak, self.cutoff
        )
        if is_torch(gram) and self.basis.shape[1] == self.space.dim:
            self.basis = self.space.orthonormal_basis
        _check_nonnegative(self.weak)

        # Test Mx = λGx against the columns of Q. Writing x = Qy gives
        # H y = λ y with H = Q* M Q, since Q* G Q = I.
        reduced = self.basis.conj().T @ self.weak @ self.basis
        self.reduced = (reduced + reduced.conj().T) * 0.5
        self.retained_rank = self.basis.shape[1]

    def _full_spectrum(self):
        """Return all eigenvalues and orthonormal eigenvectors of H."""
        matrix = self.reduced
        if is_torch(matrix):
            return eigh(matrix)
        return linalg.eigh(matrix.toarray() if sparse.issparse(matrix) else matrix)


class ShiftedResolvent(_CheckedEnergy):
    """
    Factor H + θI once and reuse it for solves and low eigenmodes.

    Parameters
    ----------
    operator : LinearOperator
        Nonnegative self-adjoint operator A on a single tensor space.
    shift : float
        Positive θ. The mode with eigenvalue λ is scaled by 1/(λ + θ).
    """

    def __init__(self, operator, shift):
        if isinstance(shift, bool) or not isinstance(shift, Real):
            raise ValueError("shift must be a positive real number.")
        if not np.isfinite(shift) or shift <= 0:
            raise ValueError("shift must be positive and finite.")
        super().__init__(operator)
        self.shift = float(shift)
        rank = self.retained_rank
        if not rank:
            return
        try:
            if is_torch(self.reduced):
                xp = namespace(self.reduced)
                shifted = self.reduced + self.shift * eye(rank, self.reduced)
                self._solve = partial(xp.cholesky_solve, input2=xp.linalg.cholesky(shifted))
            elif sparse.issparse(self.reduced):
                shifted = self.reduced + self.shift * sparse.eye(rank)
                # Order for a symmetric matrix. A positive one needs no pivoting.
                self._solve = sparse_linalg.splu(
                    shifted.tocsc(),
                    permc_spec="MMD_AT_PLUS_A",
                    diag_pivot_thresh=0.0,
                    options=dict(SymmetricMode=True),
                ).solve
            else:
                shifted = self.reduced + self.shift * np.eye(rank)
                self._solve = partial(linalg.cho_solve, linalg.cho_factor(shifted))
        except (np.linalg.LinAlgError, RuntimeError) as error:
            raise np.linalg.LinAlgError(
                "Shifted factorisation failed. Try a larger shift."
            ) from error

    def __call__(self, tensor):
        """
        Solve (A + θI)u = f in the retained space.

        Parameters
        ----------
        tensor : Tensor
            Right side f in the domain of A, with any batch shape.

        Returns
        -------
        Tensor
            Solution u in the same space and with the same batch shape.
        """
        if getattr(tensor, "space", None) != self.space:
            raise ValueError("Expected a tensor from the resolvent domain.")
        coefficients = tensor.coeffs
        if not self.retained_rank or 0 in coefficients.shape:
            return self.space.wrap(namespace(coefficients).zeros_like(coefficients))

        # One right side per column. Take inner products with Q, solve
        # (H + θI)y = Q*Gf, then lift u = Qy back to the original trials.
        columns = coefficients.reshape(-1, self.space.dim).T
        weighted = promote_for_signal(self.gram, columns) @ columns
        load = promote_for_signal(self.basis, columns).conj().T @ weighted
        if is_complex(load) and not is_complex(self.reduced):
            # The factor is real, so solve for each part in its precision.
            real, imag = asarray(load.real, self.reduced), asarray(load.imag, self.reduced)
            solution = self._solve(real) + 1j * self._solve(imag)
        else:
            solution = self._solve(load)
        lifted = promote_for_signal(self.basis, solution) @ solution
        return self.space.wrap(lifted.T.reshape(coefficients.shape))

    def _lowest_modes(self, k):
        """The k largest resolvent eigenvalues give the k smallest energies."""
        n = self.retained_rank
        inverse = sparse_linalg.LinearOperator((n, n), self._solve, dtype=self.reduced.dtype)
        try:
            gains, modes = sparse_linalg.eigsh(inverse, k=k, which="LA")
        except sparse_linalg.ArpackNoConvergence as error:
            raise RuntimeError("Shift-invert failed to converge. Try a different shift.") from error
        if np.any(gains <= 0):
            raise np.linalg.LinAlgError("Nonpositive resolvent eigenvalue.")

        # s = 1/(λ + θ). Undo the shift and order by increasing λ.
        order = np.argsort(gains)[::-1]
        return 1 / gains[order] - self.shift, modes[:, order]

    def spectrum(self, *, k=None, eigvals_only=False, return_info=False):
        """
        Return the k lowest eigenvalues of A in ascending order.

        Arguments and results match LinearOperator.spectrum with
        method="shift_invert". The factorisation and shift are reused.
        """
        n = self.retained_rank
        if k is None:
            k = n
        elif isinstance(k, bool) or not isinstance(k, Integral) or not 1 <= k <= n:
            raise ValueError(f"k must be a positive integer at most the retained rank ({n}).")

        # ARPACK's complex Hermitian path needs k < n - 1. Torch keeps
        # the reduced solve on device and has no ARPACK dependency.
        if is_torch(self.reduced) or k >= n - 1:
            solver = "dense"
            values, vectors = self._full_spectrum()
            values, vectors = values[:k], vectors[:, :k]
        else:
            solver = "shift_invert"
            values, vectors = self._lowest_modes(k)

        if eigvals_only and not return_info:
            return values
        modes = self.basis @ vectors
        result = (values,) if eigvals_only else (values, self.space.wrap(modes.T))
        if not return_info:
            return result

        # Only Q* (Mx - λGx) must vanish. Discarded trials may still
        # detect a residual, so return the full norm as well.
        residual = self.weak @ modes - (self.gram @ modes) * values
        norm = namespace(residual).linalg.norm
        info = dict(
            shift=self.shift,
            rank=self.rank,
            retained_rank=n,
            cutoff=self.cutoff,
            null_defect=self.null_defect,
            solver=solver,
            projected_residual=norm(self.basis.conj().T @ residual, 2, 0),
            full_residual=norm(residual, 2, 0),
        )
        return (*result, info)

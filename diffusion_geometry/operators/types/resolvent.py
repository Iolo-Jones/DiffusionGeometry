"""Shifted Galerkin solves on the numerically retained trial space."""

from numbers import Integral, Real

import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as sla


def _max_abs(matrix):
    entries = matrix.data if sparse.issparse(matrix) else matrix
    return np.max(np.abs(entries), initial=0)


def _hermitian(matrix, n, name):
    if matrix.shape != (n, n):
        raise ValueError(f"{name} must be of shape ({n}, {n}).")
    size = _max_abs(matrix)
    eps = np.finfo(matrix.real.dtype).eps
    if not np.isfinite(size) or _max_abs(matrix - matrix.conj().T) > 16 * n * eps * size:
        raise ValueError(f"{name} must be finite and Hermitian.")
    return (matrix + matrix.conj().T) * 0.5


def _orthonormal_trials(gram, weak, cutoff):
    """Check descent before dropping any small but positive trial directions."""
    if sparse.issparse(gram):
        values = gram.diagonal().real
        if _max_abs(gram - sparse.diags(values)) > 0:
            raise ValueError("Sparse shift-invert requires a diagonal Gram matrix.")
        vectors = sparse.eye(len(values), format="csc")
    else:
        values, vectors = np.linalg.eigh(gram)

    scale = np.max(np.abs(values), initial=0)
    tol = len(values) * np.finfo(values.dtype).eps * scale
    if np.any(values < -tol):
        raise ValueError("Gram matrix must be positive semidefinite.")
    null = values <= tol
    defect = _max_abs(weak @ vectors[:, null]) if null.any() else 0.0
    if defect > 32 * len(values) * np.finfo(values.dtype).eps * _max_abs(weak):
        raise ValueError(
            "Weak energy depends on the representative of a Gram-null direction. "
            "For a projected calculation use spectrum(method='direct')."
        )

    keep = values > max(tol, cutoff)
    basis = vectors[:, keep]
    scales = 1 / np.sqrt(values[keep])
    if sparse.issparse(basis):
        basis = basis @ sparse.diags(scales)
    else:
        basis *= scales
    return basis, np.count_nonzero(~null), defect


def _check_energy(weak):
    """Reject negative energy even if a large shift would mask it."""
    n = weak.shape[0]
    scale = _max_abs(weak)
    if n == 0 or scale == 0:
        return
    tol = 32 * n * np.finfo(weak.real.dtype).eps * scale
    if sparse.issparse(weak):
        # Symmetric diagonally dominant graph energies need no eigensolve.
        row_sums = np.asarray(abs(weak).sum(axis=1)).ravel()
        if np.all(2 * weak.diagonal().real + tol >= row_sums):
            return
        if n > 2:
            try:
                smallest = sla.eigsh(weak, k=1, which="SA", return_eigenvectors=False)[0]
            except sla.ArpackNoConvergence as error:
                raise RuntimeError("Could not verify nonnegative weak energy.") from error
            if smallest < -tol:
                raise ValueError("Weak energy must be positive semidefinite.")
            return
        weak = weak.toarray()
    try:
        linalg.cholesky(weak + tol * np.eye(n))
    except np.linalg.LinAlgError as error:
        raise ValueError("Weak energy must be positive semidefinite.") from error


class _CheckedEnergy:
    """A nonnegative weak form restricted to Gram-orthonormal trials."""

    def __init__(self, operator):
        if operator.domain != operator.codomain:
            raise ValueError("A spectral action requires an endomorphism.")
        self.space = operator.domain
        n = self.space.dim
        gram, weak = self.space.gram, operator.weak
        dtype = np.result_type(gram.dtype, weak.dtype, float)
        if sparse.issparse(weak) or sparse.issparse(gram):
            gram = sparse.csc_matrix(gram, dtype=dtype)
            weak = sparse.csc_matrix(weak, dtype=dtype)
        else:
            gram, weak = np.asarray(gram, dtype=dtype), np.asarray(weak, dtype=dtype)
        self.gram = _hermitian(gram, n, "Gram matrix")
        self.weak = _hermitian(weak, n, "Weak energy")
        self.cutoff = self.space.dg.rcond
        if not np.isfinite(self.cutoff) or self.cutoff < 0:
            raise ValueError("Gram cutoff must be finite and nonnegative.")
        self.basis, self.rank, self.null_defect = _orthonormal_trials(
            self.gram, self.weak, self.cutoff
        )
        _check_energy(self.weak)
        reduced = self.basis.conj().T @ self.weak @ self.basis
        self.reduced = (reduced + reduced.conj().T) * 0.5
        self.retained_rank = self.basis.shape[1]

    def _full_spectrum(self):
        """Dense eigenvalues and eigenvectors in the reduced coordinates."""
        h = self.reduced
        return linalg.eigh(h.toarray() if sparse.issparse(h) else h)


class ShiftedResolvent(_CheckedEnergy):
    """Reusable action of (A + shift I)⁻¹ on the retained Gram subspace.

    Q has Gram-orthonormal columns. We factor Q* M Q + shift I once and
    apply the inverse to Q* G x by solves. No dense inverse is formed.
    """

    def __init__(self, operator, shift):
        if isinstance(shift, bool) or not isinstance(shift, Real):
            raise ValueError("shift must be a positive real number.")
        if not np.isfinite(shift) or shift <= 0:
            raise ValueError("shift must be positive and finite.")
        self.shift = float(shift)
        super().__init__(operator)
        r = self.retained_rank
        if not r:
            return
        try:
            if sparse.issparse(self.reduced):
                factor = sla.splu((self.reduced + self.shift * sparse.eye(r)).tocsc())
                self._solve = factor.solve
            else:
                factor = linalg.cho_factor(self.reduced + self.shift * np.eye(r))
                self._solve = lambda rhs: linalg.cho_solve(factor, rhs)
        except (np.linalg.LinAlgError, RuntimeError) as error:
            raise np.linalg.LinAlgError("Shifted factorisation failed. Try a larger shift.") from error

    def __call__(self, tensor):
        """Apply the factorisation to one tensor or a batch of tensors."""
        if getattr(tensor, "space", None) != self.space:
            raise ValueError("Expected a tensor from the resolvent domain.")
        data = tensor.coeffs
        if not self.retained_rank or not data.size:
            return self.space.wrap(np.zeros_like(data))
        rhs = self.basis.conj().T @ (self.gram @ data.reshape(-1, self.space.dim).T)
        if np.iscomplexobj(rhs) and not np.iscomplexobj(self.reduced):
            coords = self._solve(rhs.real) + 1j * self._solve(rhs.imag)
        else:
            coords = self._solve(rhs)
        result = self.basis @ coords
        return self.space.wrap(result.T.reshape(data.shape))

    def spectrum(self, *, k=None, eigvals_only=False, return_info=False):
        """Return k lowest modes. For tiny or nearly full solves use dense eigh."""
        n = self.retained_rank
        if k is None:
            k = n
        elif isinstance(k, bool) or not isinstance(k, Integral) or not 1 <= k <= n:
            raise ValueError(f"k must be a positive integer at most the retained rank ({n}).")

        if n <= 16 or k >= n - 1:
            solver = "dense"
            values, vectors = self._full_spectrum()
            values, vectors = values[:k], vectors[:, :k]
        else:
            solver = "shift_invert"
            action = sla.LinearOperator((n, n), self._solve, dtype=self.reduced.dtype)
            try:
                s, vectors = sla.eigsh(action, k=k, which="LA")
            except sla.ArpackNoConvergence as error:
                raise RuntimeError("Shift-invert failed to converge. Try a different shift.") from error
            if np.any(s <= 0):
                raise np.linalg.LinAlgError("Nonpositive resolvent eigenvalue.")
            order = np.argsort(s)[::-1]
            values, vectors = 1 / s[order] - self.shift, vectors[:, order]

        if eigvals_only and not return_info:
            return values
        modes = self.basis @ vectors
        result = (values,) if eigvals_only else (values, self.space.wrap(modes.T))
        if return_info:
            residual = self.weak @ modes - (self.gram @ modes) * values
            info = dict(
                shift=self.shift,
                rank=self.rank,
                retained_rank=n,
                cutoff=self.cutoff,
                null_defect=self.null_defect,
                solver=solver,
                projected_residual=np.linalg.norm(self.basis.conj().T @ residual, axis=0),
                full_residual=np.linalg.norm(residual, axis=0),
            )
            return (*result, info)
        return result

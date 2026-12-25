"""Repeated solves with a self-adjoint operator, and its lowest modes."""

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import LinearOperator as MatrixFree
from scipy.sparse.linalg import eigsh, splu

from diffusion_geometry._array import eigh, eye, is_complex, is_torch, matmul, namespace


def _sparse_trials(space):
    """Orthonormal trials Q for a diagonal Gram matrix, such as that of vertex indicators."""
    masses = space.gram.diagonal()
    if not np.array_equal(space.gram, np.diag(masses)):
        raise ValueError("Sparse operators need a function basis with a diagonal Gram matrix.")
    kept = np.flatnonzero(masses > space.dg.rcond)
    shape = (len(masses), len(kept))
    return sparse.csc_matrix((masses[kept] ** -0.5, (kept, np.arange(len(kept)))), shape)


def _sparse_solver(matrix):
    """Solver for a sparse positive definite matrix."""
    # Order for a symmetric matrix. A positive one needs no pivoting.
    factor = splu(
        sparse.csc_matrix(matrix),
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options=dict(SymmetricMode=True),
    )
    # The pivots have the same signs as the eigenvalues.
    if not (factor.U.diagonal().real > 0).all():
        raise np.linalg.LinAlgError("Matrix is not positive definite")

    def solve(load):
        # A real factor only accepts real loads.
        if is_complex(load) and not is_complex(matrix):
            return factor.solve(load.real) + 1j * factor.solve(load.imag)
        return factor.solve(load)

    return solve


def _dense_solver(matrix):
    """Solver for a dense positive definite matrix."""
    factor = namespace(matrix).linalg.cholesky(matrix)
    if is_torch(matrix):
        return lambda load: namespace(load).cholesky_solve(load, factor.to(load.dtype))
    return lambda load: linalg.cho_solve((factor, True), load)


class ShiftedResolvent:
    """
    Solve (A + θI)u = f for many fields f with one factorisation.

    Let Q hold orthonormal trials for the directions that the Gram cutoff
    retains. There the operator A is the matrix H = Q* M Q, with weak matrix M.
    We factor H + θI, which must be positive, so every eigenvalue λ > −θ. A sparse
    weak matrix M stays sparse throughout.

    Parameters
    ----------
    operator : LinearOperator
        Self-adjoint operator A on a single tensor space.
    shift : float
        Positive θ. The mode with eigenvalue λ is scaled by 1/(λ + θ).
    """

    def __init__(self, operator, shift: float):
        if not operator.is_self_adjoint:
            raise ValueError("The resolvent requires a self-adjoint operator.")
        if shift is None or not 0 < shift < np.inf:
            raise ValueError("shift must be positive and finite.")
        self.space, self.shift, self._operator = operator.domain, shift, operator
        if sparse.issparse(operator.weak):
            self._basis = _sparse_trials(self.space)
            self._reduced = self._basis.T @ operator.weak @ self._basis
            self._solve = _sparse_solver(self._reduced + shift * sparse.eye(self._basis.shape[1]))
        else:
            self._basis, reduced = self.space.orthonormal_basis, operator._reduced
            self._solve = _dense_solver(reduced + shift * eye(len(reduced), reduced))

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
        # With one field per column, take inner products with Q, solve
        # (H + θI)y = Q*Gf, then lift u = Qy back to the original trials.
        columns = tensor.coeffs.reshape(-1, self.space.dim).T
        load = matmul(self._basis.conj().T, matmul(self.space.gram, columns))
        solution = matmul(self._basis, self._solve(load))
        return self.space.wrap(solution.T.reshape(tensor.coeffs.shape))

    def spectrum(self, k: int, *, eigvals_only: bool = False):
        """
        Find the k lowest eigenvalues of A and their modes.

        A sparse operator uses shift-invert iteration. The inverse has eigenvalues
        1/(λ + θ), of which the largest are well separated if θ is small, so a few
        solves find them. For a dense operator the full spectrum is faster.

        Parameters
        ----------
        k : int
            Number of modes.
        eigvals_only : bool, optional
            Omit the eigenvectors if True.

        Returns
        -------
        eigenvalues : ndarray
            Shape (k,), in increasing order.
        eigenvectors : Tensor, optional
            A batch of k modes, one per eigenvalue.
        """
        n = self._basis.shape[1]
        if not 1 <= k <= n:
            raise ValueError(f"k must be between 1 and the number of retained directions ({n}).")
        if not sparse.issparse(self._basis):
            values, vectors = self._operator._eigensystem
        elif k >= n - 1:
            # The iteration needs k < n − 1.
            values, vectors = eigh(self._reduced.toarray())
        else:
            inverse = MatrixFree((n, n), self._solve, dtype=self._reduced.dtype)
            # A fixed start gives the same modes every time.
            start = np.random.default_rng(0).standard_normal(n)
            values, vectors = eigsh(self._reduced, k, sigma=-self.shift, OPinv=inverse, v0=start)
            order = values.argsort()
            values, vectors = values[order], vectors[:, order]
        values, vectors = values[:k], vectors[:, :k]
        if eigvals_only:
            return values
        return values, self.space.wrap(matmul(self._basis, vectors).T)

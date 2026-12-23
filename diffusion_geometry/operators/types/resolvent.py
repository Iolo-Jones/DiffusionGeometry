"""Repeated solves with a self-adjoint operator, and its lowest modes."""

import numpy as np
from scipy import linalg
from scipy.sparse.linalg import LinearOperator as MatrixFree
from scipy.sparse.linalg import eigsh

from diffusion_geometry._array import eigh, eye, is_torch, matmul, namespace


class ShiftedResolvent:
    """
    Solve (A + θI)u = f for many fields f with one factorisation.

    Let Q hold orthonormal trials for the directions that the Gram cutoff
    retains. There the operator A is the matrix H = Q* M Q, with weak matrix M.
    We factor H + θI = LL* by Cholesky, which needs every eigenvalue λ > −θ.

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
        self.space, self.shift = operator.domain, shift
        self._reduced = operator._reduced
        shifted = self._reduced + shift * eye(len(self._reduced), self._reduced)
        # Raises LinAlgError unless A + θI is positive.
        self._factor = namespace(shifted).linalg.cholesky(shifted)

    def _solve(self, load):
        """Solve (H + θI)y = load for each column."""
        if is_torch(load):
            return namespace(load).cholesky_solve(load, self._factor.to(load.dtype))
        return linalg.cho_solve((self._factor, True), load)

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
        basis = self.space.orthonormal_basis
        columns = tensor.coeffs.reshape(-1, self.space.dim).T
        load = matmul(basis.conj().T, matmul(self.space.gram, columns))
        solution = matmul(basis, self._solve(load))
        return self.space.wrap(solution.T.reshape(tensor.coeffs.shape))

    def spectrum(self, k: int, *, eigvals_only: bool = False):
        """
        Find the k lowest eigenvalues of A and their modes.

        The k largest eigenvalues s = 1/(λ + θ) of the inverse are well separated
        if θ is small, so a few solves find them. This is faster than the full
        spectrum when k is much smaller than the number of retained directions.
        Torch computes the full spectrum in either case.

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
        n = len(self._reduced)
        if not 1 <= k <= n:
            raise ValueError(f"k must be between 1 and the number of retained directions ({n}).")
        if is_torch(self._reduced) or k >= n - 1:
            values, vectors = eigh(self._reduced)
            values, vectors = values[:k], vectors[:, :k]
        else:
            inverse = MatrixFree((n, n), self._solve, dtype=self._reduced.dtype)
            # A fixed start gives the same modes every time.
            start = np.random.default_rng(0).standard_normal(n)
            gains, vectors = eigsh(inverse, k, which="LA", v0=start)
            values, vectors = 1 / gains[::-1] - self.shift, vectors[:, ::-1]
        if eigvals_only:
            return values
        return values, self.space.wrap(matmul(self.space.orthonormal_basis, vectors).T)

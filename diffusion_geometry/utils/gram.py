"""Gram solves for weak fits. The coefficient axis comes last."""

import numpy as np


def solve_gram(gram, rhs, *, method="cutoff", cutoff=None, alpha=None, return_info=False):
    """Solve G c = b for a Gram matrix and right sides of shape (..., m).

    Cutoff retains eigenvalues strictly above an absolute threshold (default
    1e-5). Tikhonov solves (G + alpha I)c = b using every direction. Direct
    requires numerical full rank. With return_info, also return diagnostics
    including the residual against the original G.
    """
    gram, rhs = np.asarray(gram), np.asarray(rhs)
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1]:
        raise ValueError("Expected a square Gram matrix.")
    if rhs.shape[-1:] != gram.shape[:1]:
        raise ValueError("The last RHS axis must match the Gram dimension.")
    if not np.isfinite(gram).all() or not np.allclose(gram, gram.conj().T):
        raise ValueError("Expected a finite Hermitian Gram matrix.")
    if cutoff is not None and method != "cutoff":
        raise ValueError("cutoff applies only to the cutoff method.")
    if alpha is not None and method != "tikhonov":
        raise ValueError("alpha applies only to the tikhonov method.")

    values, vectors = np.linalg.eigh(gram)
    scale = float(values.max(initial=0))
    tol = np.finfo(values.dtype).eps * len(values) * scale
    if np.any(values < -tol):
        raise ValueError("Gram matrix must be positive semidefinite.")
    values = np.maximum(values, 0)
    rank = np.count_nonzero(values > tol)
    if method == "cutoff":
        cutoff = 1e-5 if cutoff is None else cutoff
        if not np.isfinite(cutoff) or cutoff < 0:
            raise ValueError("cutoff must be finite and nonnegative.")
        factors = np.divide(1, values, out=np.zeros_like(values), where=values > cutoff)
    elif method == "tikhonov":
        if alpha is None or not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("tikhonov requires finite alpha > 0.")
        factors = 1 / (values + alpha)
    elif method == "direct":
        if rank < len(values):
            raise np.linalg.LinAlgError("direct requires a full-rank Gram matrix.")
        factors = 1 / values
    else:
        raise ValueError("method must be cutoff, tikhonov or direct.")

    coeffs = ((rhs @ vectors.conj()) * factors) @ vectors.T
    if not return_info:
        return coeffs
    return coeffs, {
        "rank": rank,
        "scale": scale,
        "cutoff": cutoff,
        "alpha": alpha,
        "effective_dimension": float(values @ factors),
        "residual": np.linalg.norm(coeffs @ gram.T - rhs, axis=-1),
    }

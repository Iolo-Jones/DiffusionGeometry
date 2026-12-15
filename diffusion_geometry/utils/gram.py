"""Recover coefficients from inner products with a family of functions."""

import numpy as np

from diffusion_geometry._array import asarray, eye, is_torch, namespace


def solve_gram(gram, rhs, *, method="cutoff", cutoff=None, alpha=None, return_info=False):
    """
    Fit f ≈ ∑ᵢ cᵢ φᵢ by solving the normal equations Gc = b.

    For orthonormal functions, cᵢ = ⟨φᵢ, f⟩. When two functions are
    nearly identical, small errors in these inner products can produce
    large, opposite coefficients. The choice of method controls how much
    of that difference to keep.

    Parameters
    ----------
    gram : ndarray, shape (m, m)
        Positive semidefinite Gram matrix Gᵢⱼ = ⟨φᵢ, φⱼ⟩.
    rhs : ndarray, shape (..., m)
        Inner products bᵢ = ⟨φᵢ, f⟩ for one or more functions f.
    method : {"cutoff", "tikhonov", "direct"}
        Cutoff discards small eigenvalues. Tikhonov solves (G + αI)c = b.
        Direct solves Gc = b and requires numerical full rank.
    cutoff : float, optional
        Absolute threshold for cutoff. Keep eigenvalues strictly above
        this value (default 1e-5).
    alpha : float, optional
        Positive coefficient penalty α, required for Tikhonov.
    return_info : bool, optional
        If True, also return diagnostics for the fit.

    Returns
    -------
    coeffs : ndarray, shape (..., m)
        Coefficients c in the original family.
    info : dict, optional
        Numerical rank, largest eigenvalue, parameters, residual ‖Gc − b‖
        and effective dimension (sum of the fitted fractions per mode).
    """
    gram, rhs = asarray(gram), asarray(rhs, gram)
    xp = namespace(gram)
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1]:
        raise ValueError("Expected a square Gram matrix.")
    if rhs.shape[-1:] != gram.shape[:1]:
        raise ValueError("The last axis of rhs must match the Gram dimension.")
    if not xp.isfinite(gram).all() or not xp.allclose(gram, gram.conj().T):
        raise ValueError("Expected a finite Hermitian Gram matrix.")
    if cutoff is not None and method != "cutoff":
        raise ValueError("cutoff applies only to the cutoff method.")
    if alpha is not None and method != "tikhonov":
        raise ValueError("alpha applies only to the tikhonov method.")

    # Roundoff can turn an exact zero into a small negative eigenvalue.
    # This numerical tolerance is independent of the user's cutoff.
    if is_torch(gram):
        eigenvalues = xp.linalg.eigvalsh(gram)
    else:
        eigenvalues, eigenvectors = xp.linalg.eigh(gram)
    scale = eigenvalues.max() if len(eigenvalues) else 0.
    roundoff = xp.finfo(eigenvalues.dtype).eps * len(eigenvalues) * scale
    if (eigenvalues < -roundoff).any():
        raise ValueError("Gram matrix must be positive semidefinite.")
    eigenvalues = eigenvalues.clamp_min(0) if is_torch(gram) else np.maximum(eigenvalues, 0)
    rank = xp.count_nonzero(eigenvalues > roundoff)

    # In the eigenbasis each equation is just λ c = b.
    if method == "cutoff":
        cutoff = 1e-5 if cutoff is None else cutoff
        if not np.isfinite(cutoff) or cutoff < 0:
            raise ValueError("cutoff must be finite and nonnegative.")
        keep = eigenvalues > cutoff
        inverse = xp.zeros_like(eigenvalues)
        inverse[keep] = 1 / eigenvalues[keep]
    elif method == "tikhonov":
        if alpha is None or not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("tikhonov requires finite alpha > 0.")
        inverse = 1 / (eigenvalues + alpha)
    elif method == "direct":
        if rank < len(eigenvalues):
            raise np.linalg.LinAlgError("direct requires a full-rank Gram matrix.")
        inverse = 1 / eigenvalues
    else:
        raise ValueError("method must be cutoff, tikhonov or direct.")

    # Each right-hand side is stored as a row. Rotate into the eigenbasis,
    # scale each component, then rotate back.
    if not is_torch(gram):
        coordinates = rhs @ eigenvectors.conj()
        coeffs = (coordinates * inverse) @ eigenvectors.T
    elif method == "cutoff":
        coeffs = rhs @ xp.linalg.pinv(gram, hermitian=True, atol=cutoff, rtol=0.).T
    else:
        # Solve directly to avoid differentiating eigenvectors inside a
        # repeated eigenspace. Flatten batches into columns of right sides.
        matrix = gram if alpha is None else gram + alpha * eye(len(gram), gram)
        coeffs = xp.linalg.solve(matrix, rhs.reshape(-1, len(gram)).T).T.reshape(rhs.shape)
    if not return_info:
        return coeffs
    return coeffs, {
        "rank": rank,
        "scale": scale,
        "cutoff": cutoff,
        "alpha": alpha,
        "effective_dimension": eigenvalues @ inverse,
        "residual": xp.linalg.norm(coeffs @ gram.T - rhs, 2, -1),
    }

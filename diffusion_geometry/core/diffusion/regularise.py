from functools import partial

import numpy as np


def regularise_diffusion(
    x: np.ndarray, kernel: np.ndarray, nbr_indices: np.ndarray
) -> np.ndarray:
    """
    Regularise x using diffusion steps (averaging over neighbors).

    Parameters
    ----------
    x : array
        Input signal.
        Shape: [n, ...]
    kernel : array
        Diffusion kernel.
        Shape: [n, k] or [n, n] sparse
    nbr_indices : array
        Indices of neighbors (if kernel is dense/local).
        Shape: [n, k]

    Returns
    -------
    x_reg : array
        Regularised signal.
        Shape: [n, ...]
    """
    x_flat = x.reshape(kernel.shape[0], -1)
    nbrs_x = x_flat[nbr_indices]
    # x_reg(p) = sum_k K(p, k) * x(nbr_k)
    x_reg_flat = (kernel[:, :, None] * nbrs_x).sum(axis=1)
    return x_reg_flat.reshape(x.shape)


def _bandlimit_basis(u: np.ndarray, measure: np.ndarray) -> np.ndarray:
    """Choose a weighted orthonormal basis for the same space of signals."""
    gram = u.conj().T @ (measure[:, None] * u)
    if np.allclose(gram, np.eye(u.shape[1]), atol=1e-12, rtol=1e-12):
        return u

    # Drop only numerical dependencies. Scaling the whole measure leaves
    # the projection unchanged, independently of any fit regularisation.
    _, singular, vh = np.linalg.svd(np.sqrt(measure)[:, None] * u, full_matrices=False)
    tol = max(u.shape) * np.finfo(singular.dtype).eps * singular.max(initial=0)
    keep = singular > tol
    return (u @ vh[keep].conj().T) / singular[keep]


def _project(x, *, basis, measure):
    x_flat = x.reshape(basis.shape[0], -1)
    coeffs = basis.conj().T @ (measure[:, None] * x_flat)
    return (basis @ coeffs).reshape(x.shape)


def bandlimit_projection(u: np.ndarray, measure: np.ndarray):
    """Prepare a weighted projection once for repeated smoothing calls."""
    return partial(_project, basis=_bandlimit_basis(u, measure), measure=measure)


def regularise_bandlimit(
    x: np.ndarray, u: np.ndarray, measure: np.ndarray
) -> np.ndarray:
    """Project a signal (n, ...) onto the columns of u in the given measure.

    The columns may be nonorthogonal or redundant. For W = diag(measure),
    the projection is U (U* W U)⁺ U* W, applied to each signal independently.
    """
    return bandlimit_projection(u, measure)(x)

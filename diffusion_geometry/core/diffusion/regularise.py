from functools import partial

import numpy as np

from diffusion_geometry._array import is_torch, namespace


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
    """Orthonormalise the columns of U for ⟨f, g⟩ = ∑ᵢ μᵢ fᵢ* gᵢ."""
    gram = u.conj().T @ (measure[:, None] * u)
    if np.allclose(gram, np.eye(u.shape[1]), atol=1e-12, rtol=1e-12):
        return u

    # If √W U = Q Σ V*, then B = U V Σ⁻¹ satisfies B* W B = I.
    # Keep every numerically independent direction, even if μ is rescaled.
    weighted_basis = np.sqrt(measure)[:, None] * u
    _, singular_values, vh = np.linalg.svd(weighted_basis, full_matrices=False)
    roundoff = max(u.shape) * np.finfo(singular_values.dtype).eps
    keep = singular_values > roundoff * singular_values.max(initial=0)
    return (u @ vh[keep].conj().T) / singular_values[keep]


def _project(x, *, basis, measure):
    """Project each signal onto the weighted orthonormal basis B."""
    signals = x.reshape(basis.shape[0], -1)
    coefficients = basis.conj().T @ (measure[:, None] * signals)
    return (basis @ coefficients).reshape(x.shape)


def bandlimit_projection(u: np.ndarray, measure: np.ndarray):
    """Prepare the basis once and return the map x ↦ B B* W x."""
    if is_torch(u):
        root = measure.sqrt()[:, None]
        dual = namespace(u).linalg.pinv(root * u) * root.T

        def project(x):
            return (u @ (dual @ x.reshape(len(u), -1))).reshape(x.shape)

        return project
    return partial(_project, basis=_bandlimit_basis(u, measure), measure=measure)


def regularise_bandlimit(
    x: np.ndarray, u: np.ndarray, measure: np.ndarray
) -> np.ndarray:
    """
    Smooth a signal by keeping its projection onto the chosen functions.

    If the only function is constant, this replaces every value by the
    weighted mean. With several functions we fit them simultaneously.

    Parameters
    ----------
    x : ndarray, shape (n, ...)
        Signals with the sample points on the first axis.
    u : ndarray, shape (n, m)
        Values of the m functions at the sample points. Columns may overlap.
    measure : ndarray, shape (n,)
        Nonnegative masses μᵢ defining W = diag(μ).

    Returns
    -------
    ndarray
        The weighted projection U (U* W U)⁺ U* W x, with the same shape as x.
    """
    return bandlimit_projection(u, measure)(x)

import numpy as np

from diffusion_geometry._array import eigh, is_torch, map_rows, namespace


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
    width = kernel.shape[1] * x_flat.shape[1]

    def average(rows):
        # x_reg(p) = sum_k K(p, k) * x(nbr_k)
        return (kernel[rows, None, :] @ x_flat[nbr_indices[rows]])[:, 0]

    return map_rows(average, len(x_flat), width, x_flat).reshape(x.shape)


def bandlimit_projection(u: np.ndarray, measure: np.ndarray):
    """
    Return the map x ↦ x_reg that projects x onto the span of the columns
    of u, orthogonally in L²(μ). Precomputes everything that does not depend on x.

    With W = diag(μ), the projection is u (u* W u)⁺ u* W = u pinv(√W u) √W.
    The pseudo-inverse handles bases that are not orthonormal for μ, or are
    linearly dependent.
    """
    xp = namespace(u)
    root = xp.sqrt(measure)[:, None]
    dual = xp.linalg.pinv(root * u) * root.T  # [n0, n]

    def project(x):
        x_flat = x.reshape(u.shape[0], -1)
        return (u @ (dual @ x_flat)).reshape(x.shape)

    return project


def regularise_bandlimit(
    x: np.ndarray, u: np.ndarray, measure: np.ndarray
) -> np.ndarray:
    """
    Regularise x by projecting onto the span of the coefficient functions.

    Parameters
    ----------
    x : array
        Input signal.
        Shape: [n, ...]
    u : array
        Coefficient functions φ_i.
        Shape: [n, n0]
    measure : array
        Measure μ.
        Shape: [n]

    Returns
    -------
    x_reg : array
        Bandlimited signal.
        Shape: [n, ...]
    """
    return bandlimit_projection(u, measure)(x)


def principal_components(x: np.ndarray, r: int) -> np.ndarray:
    """The r orthogonal projections of the points x [n, d] with the largest variance. [n, r]"""
    fixed = x.detach() if is_torch(x) else x  # directions have no stable gradient
    centred = fixed - fixed.mean(0)
    _, directions = eigh(centred.T @ centred)
    return x @ directions[:, -r:]

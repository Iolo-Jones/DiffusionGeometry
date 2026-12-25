"""
Curvature of a manifold from its immersion, by the Gauss equation.

Diffusion geometry does not assume that the data has a dimension. These functions do:
they need the dimension d of the manifold, and an isometric immersion x. See
Manifold Diffusion Geometry, https://arxiv.org/abs/2411.04100.
"""

from diffusion_geometry._array import contract, namespace
from diffusion_geometry._blocks import map_rows


def tangent_frame(dg, d):
    """
    Orthonormal basis e_1, ..., e_d of the estimated tangent space at each point.

    On a d-dimensional manifold the matrix Γ(x_i, x_j) projects onto the tangent
    space, so its d leading eigenvectors span it.

    Parameters
    ----------
    dg : DiffusionGeometry
        Diffusion geometry of the manifold.
    d : int
        Dimension of the manifold.

    Returns
    -------
    frame : array
        Eigenvectors in the immersion coordinates, one per column.
        Shape: [n, dim, d]
    """
    return _leading_eigenspace(dg, d)[1]


def second_fundamental_form(dg, d):
    """
    Second fundamental form α(e_i, e_j), the normal part of the Hessian of x.

    By the Gauss equation it determines the Riemann curvature,
    R(X, Y, Z, W) = ⟨α(Y, Z), α(X, W)⟩ - ⟨α(X, Z), α(Y, W)⟩.

    Parameters
    ----------
    dg : DiffusionGeometry
        Diffusion geometry of the manifold.
    d : int
        Dimension of the manifold.

    Returns
    -------
    alpha : array
        Normal vectors α(e_i, e_j), where e_i are the columns of tangent_frame(dg, d).
        Shape: [n, d, d, dim]
    """
    eigenvalues, frame = _leading_eigenspace(dg, d)
    hessian = contract("pabk,pai,pbj->pijk", dg.cache.hessian_coords, frame, frame)
    tangential = contract("pijk,pkl,pml->pijm", hessian, frame, frame)
    # Diffusion finds Γ up to a constant. The leading eigenvalues should average
    # to one, and the Hessian is quadratic in Γ.
    scale = namespace(eigenvalues).quantile(eigenvalues.mean(1), 0.5)
    return (hessian - tangential) / scale**2


def scalar_curvature(dg, d):
    """
    Scalar curvature by the Gauss equation, regularised.

    S = ∑_ij R(e_i, e_j, e_j, e_i) = |∑_i α(e_i, e_i)|² - ∑_ij |α(e_i, e_j)|²

    On a surface this is twice the Gaussian curvature. It takes one derivative less
    than dg.sectional_curvature and is more accurate on random samples.

    Parameters
    ----------
    dg : DiffusionGeometry
        Diffusion geometry of the manifold.
    d : int
        Dimension of the manifold.

    Returns
    -------
    S : array
        Scalar curvature at each data point.
        Shape: [n]
    """
    alpha = second_fundamental_form(dg, d)
    trace = contract("piia->pa", alpha)
    return dg.triple.regularise((trace**2).sum(1) - (alpha**2).sum((1, 2, 3)))


def _leading_eigenspace(dg, d):
    """The d largest eigenvalues [n, d] and eigenvectors [n, dim, d] of Γ(x_i, x_j)."""
    if not 1 <= d <= dg.dim:
        raise ValueError(f"The dimension must be between 1 and {dg.dim}, but got {d}.")
    gamma = dg.cache.gamma_coords
    xp = namespace(gamma)

    def leading(rows):
        values, vectors = xp.linalg.eigh(gamma[rows])
        return xp.concatenate((values[:, None, -d:], vectors[:, :, -d:]), 1)

    # On a GPU each matrix needs far more workspace than its own size, and one
    # call for 50,000 of them fails. This width gives blocks of 4096 in float32.
    pairs = map_rows(leading, dg.n, 4096, gamma)
    return pairs[:, 0], pairs[:, 1:]

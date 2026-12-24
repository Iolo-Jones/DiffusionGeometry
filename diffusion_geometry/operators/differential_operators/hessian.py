from diffusion_geometry._array import indices
from diffusion_geometry._blocks import integrate
from diffusion_geometry.utils.basis_utils import get_symmetric_basis_indices


def hessian_functions(u, coords, gamma_coords, gamma_mixed, cdc):
    """
    Computes the pointwise Hessian tensor H(φ_I)(∇x_i, ∇x_j).
    H(f)(∇x_i, ∇x_j) = 1/2 ( Γ(x_i, Γ(x_j, f)) + Γ(x_j, Γ(x_i, f)) - Γ(f, Γ(x_i, x_j)) )

    Parameters
    ----------
    u : array
        Values of the coefficient functions φ_I.
        Shape: [n, n0]
    coords : array
        Coordinates x_i.
        Shape: [n, d]
    gamma_coords : array
        Coordinate carré du champ Γ(x_i, x_j).
        Shape: [n, d, d]
    gamma_mixed : array
        Mixed carré du champ Γ(x_i, φ_I).
        Shape: [n, d, n0]
    cdc : callable
        Function to compute carré du champ Γ(f, h).

    Returns
    -------
    H : array
        Pointwise Hessian for the pairs i ≤ j of the symmetric tensor basis.
        Shape: [n, d_sym, n0] where d_sym = d * (d + 1) / 2
    """
    i, j = indices(get_symmetric_basis_indices(coords.shape[1]), coords).T
    iterated = cdc(coords, gamma_mixed)  # Γ(x_i, Γ(x_j, φ_I)), of shape [n, d, d, n0]
    return 0.5 * (iterated[:, i, j] + iterated[:, j, i] - cdc(gamma_coords[:, i, j], u))


def hessian_coords(coords, gamma_coords, cdc):
    """
    Computes Hessian of the coordinates H(x_k)(∇x_i, ∇x_j).

    Returns
    -------
    H : array
        Pointwise coordinate Hessian tensor.
        Shape: [n, d, d, d]
    """

    # Γ(x_i, Γ(x_j, x_k))
    gamma_composed = cdc(coords, gamma_coords)  # (n, d, d, d)

    # Compute the Hessian as a 4-tensor of shape [n, d, d, d].
    H = 0.5 * (
        gamma_composed  # Γ(x_i, Γ(x_j, x_k))
        + gamma_composed.swapaxes(1, 2)  # Γ(x_j, Γ(x_i, x_k))
        - gamma_composed.swapaxes(1, 3).swapaxes(1, 2)  # Γ(x_k, Γ(x_i, x_j))
    )

    return H


def hessian_02_sym_weak(u, hessian_matrix, measure, n_coefficients, n_coordinates):
    """
    Weak formulation of the Hessian as a symmetric (0,2)-tensor.

    The off-diagonal entries are weighted by 2 to align with the
    symmetric basis convention.

    Parameters
    ----------
    u : array
        Values of the coefficient functions φ_I.
        Shape: [n, n0]
    hessian_matrix : array
        Pointwise Hessian H(φ_I)(∇x_j, ∇x_k) for the pairs j ≤ k.
        Shape: [n, d_sym, n0]
    measure : array
        Measure μ.
        Shape: [n]
    n_coefficients : int
        Number of coefficient functions (n1).
    n_coordinates : int
        Number of coordinates d.

    Returns
    -------
    H_sym : matrix
        Weak symmetric Hessian operator matrix.
        Shape: [n1 * d_sym, n0]
    """
    j, k = indices(get_symmetric_basis_indices(n_coordinates), u).T
    # ⟨H(φ_I), φ_i dx_j ⊗ dx_k⟩ = ∫ φ_i H(φ_I)(∇x_j, ∇x_k) dμ
    # p: point index, i: test coeff index, J: pair (j, k), I: input coeff index
    weak = integrate("pi,pJI,p->iJI", u[:, :n_coefficients], hessian_matrix, measure)
    # Off-diagonal entries of a symmetric tensor count twice.
    return (weak * (1 + (j != k))[:, None]).reshape(-1, u.shape[1])

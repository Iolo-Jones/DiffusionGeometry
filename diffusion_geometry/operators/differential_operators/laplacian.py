from opt_einsum import contract

from diffusion_geometry._array import asarray, indices
from diffusion_geometry.utils.basis_utils import kp1_children_and_signs


def up_delta_weak(
    gamma_functions,
    gamma_mixed,
    gamma_coords,
    compound_matrices,
    compound_matrices_km1,
    measure,
    k,
    n_coefficients=None,
):
    """
    Computes the weak up-Laplacian (up-Hodge energy) matrix on k-forms.

    Δ_up = δ d : Ωᵏ(M) ↦ Ωᵏ(M)
    ⟨ d(φ_i dx_J), d(φ_I dx_{J'}) ⟩ = ∫ g(d(φ_i dx_J), d(φ_I dx_{J'})) dμ

    Laplace expansion of the determinant along its first row and column:
    det([[a, b],[c, D]]) = a det(D) - ∑_{r,s} (-1)^{r+s} b_r c_s det(D without row s, column r)
    The minors of D are entries of the (k-1)-th compound matrix, so nothing is inverted.

    Parameters
    ----------
    gamma_functions : array
        Carré du champ among coefficient functions Γ(φ_i, φ_I).
        Shape: [n, n0, n0]
    gamma_mixed : array
        Mixed carré du champ between coordinates and coefficient functions Γ(x_j, φ_i).
        Shape: [n, d, n0]
    gamma_coords : array
        Coordinate carré du champ matrices Γ(x_i, x_j).
        Shape: [n, d, d]
    compound_matrices : array
        Pre-computed k-th compound matrices of gamma_coords. Required for k > 1.
        Shape: [n, Ck, Ck]
    compound_matrices_km1 : array
        Pre-computed (k-1)-th compound matrices of gamma_coords. Required for k > 1.
        Shape: [n, C_{k-1}, C_{k-1}]
    measure : array
        Measure μ.
        Shape: [n]
    k : int
        Degree of the form (0 <= k < d).
    n_coefficients : int, optional
        Number of coefficient functions to use for k > 0.

    Returns
    -------
    up_delta_w : matrix
        Weak up-Laplacian operator matrix.
        Shape: [n1 * C_k, n1 * C_k]
    """
    n, dim, _ = gamma_mixed.shape
    assert 0 <= k < dim, f"Form degree k={k} must be between 0 and {dim-1}"

    if k == 0:
        # For 0-forms, up_w = ⟨dφ_i, dφ_I⟩ = ∫ Γ(φ_i, φ_I) dμ
        # Shape: (n), (n, n0, n0) -> (n0, n0)
        # p: point index, i, I: coefficient function indices
        return contract("p,piI->iI", measure, gamma_functions)

    assert n_coefficients is not None, "n_coefficients must be provided for k > 0"
    n1 = n_coefficients

    if k == 1:
        # When k=1, this is the standard
        # det([[a, b],[c, d]]) = ad - bc
        # Compute the two terms separately (n1, dim, n1, dim).

        # term1: ∫ ad dμ = ∫ Γ(φ_i, φ_I) Γ(x_j, x_k) dμ
        # Shape: (n), (n, n1, n1), (n, d, d) -> (n1, d, n1, d)
        # p: point index, i, l: coefficient function indices, k, j: coordinate indices
        term1 = contract(
            "p,pik,pjl->ijkl", measure, gamma_functions[:,
                                                        :n1, :n1], gamma_coords
        )

        # term2: ∫ bc dμ = ∫ Γ(x_l, φ_i) Γ(x_j, φ_I) dμ
        # Shape: (n), (n, d, n1), (n, d, n1) -> (n1, d, n1, d)
        # p: point index, i, k: output/input coeff indices, l, j: coordinate indices
        term2 = contract(
            "p,pli,pjk->ijkl", measure, gamma_mixed[:,
                                                    :, :n1], gamma_mixed[:, :, :n1]
        )
        integral = term1 - term2
        return integral.reshape(n1 * dim, n1 * dim)

    # children[J, r] is the index of J \ {j_r} among the (k-1)-form basis elements.
    _, idx_k, children, signs = kp1_children_and_signs(dim, k - 1)
    Ck = idx_k.shape[0]
    idx_k, children = indices(idx_k, gamma_mixed), indices(children, gamma_mixed)
    signs = asarray(signs.copy(), gamma_mixed)

    # p: point index, i, I: coefficient function indices, j, J: k-form basis indices,
    # r, s: terms in the Laplace expansion

    # term1: ∫ a det(D) dμ = ∫ Γ(φ_i, φ_I) det(Γ(x_j, x_J)) dμ
    # Shape: (n), (n, n1, n1), (n, Ck, Ck) -> (n1, Ck, n1, Ck)
    term1 = contract(
        "p,piI,pjJ->ijIJ", measure, gamma_functions[:, :n1, :n1], compound_matrices
    )

    # Integrate all products Γ(x_a, φ_i) Γ(x_b, φ_I) det(Γ(x_L, x_K)) at once, for single
    # coordinates a, b and (k-1)-form indices K, L. The terms of the expansion are entries
    # of this array, which is much faster than expanding the determinant at each point.
    # Shape: (n), (n, d, n1), (n, d, n1), (n, C_{k-1}, C_{k-1})
    #        -> (d, C_{k-1}, d, C_{k-1}, n1, n1)
    rows = gamma_mixed[:, :, :n1]
    products = contract(
        "p,pai,pbI,pLK->aKbLiI", measure, rows, rows, compound_matrices_km1
    )

    # term2: ∑_{r,s} (-1)^{r+s} ∫ Γ(φ_i, x_{J_r}) Γ(x_{j_s}, φ_I) minor dμ,
    # where the minor is det(Γ(x_{j \ j_s}, x_{J \ J_r}))
    # Shape: (Ck, k, Ck, k, n1, n1), (k), (k) -> (n1, Ck, n1, Ck)
    terms = products[idx_k[:, :, None, None], children[:, :, None, None], idx_k, children]
    term2 = contract("JrjsiI,r,s->ijIJ", terms, signs, signs)
    integral = term1 - term2

    return integral.reshape(n1 * Ck, n1 * Ck)

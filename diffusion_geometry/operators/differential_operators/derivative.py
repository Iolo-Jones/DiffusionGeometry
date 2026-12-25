
from diffusion_geometry._array import asarray, contract, indices
from diffusion_geometry._blocks import integrate
from diffusion_geometry.utils.basis_utils import kp1_children_and_signs


def derivative_weak(u, gamma_mixed, compound_matrices_k, measure, k, n_coefficients):
    """
    Computes the weak exterior derivative of k-forms.

    d : Ωᵏ(M) ↦ Ωᵏ⁺¹(M)
    ⟨ d(φ_i dx_J), φ_I dx_{J'} ⟩ = ∫ φ_I det(Γ(dφ_i | dx_J, dx_{J'})) dμ

    The determinant is expanded along the row of φ_i, with one term for each
    index j'_r of J' and its complement J' \\ {j'_r}.

    Parameters
    ----------
    u : array
        Values of the coefficient functions φ_i.
        Shape: [n, n0]
    gamma_mixed : array
        Mixed carré du champ Γ(x_j, φ_i) between coordinates and n_function_basis coefficient functions.
        Shape: [n, d, n_function_basis]
    compound_matrices_k : array
        Precomputed k-th compound determinants of Γ_coords. Required for k > 0.
        det(Γ(x_J, x_{J'})).
        Shape: [n, Ck, Ck] where Ck = comb(d, k)
    measure : array
        Measure μ.
        Shape: [n]
    k : int
        Degree of the form (0 <= k < d).
    n_coefficients : int
        Number of coefficient functions to retain.

    Returns
    -------
    d_w : matrix
        Weak exterior derivative matrix d^{(k),weak}.
        Shape: [n_coefficients * C_{k+1}, n_coefficients * C_k]
    """
    n1 = n_coefficients
    d = gamma_mixed.shape[1]
    assert 0 <= k < d, f"Form degree k={k} must be between 0 and {d-1}"

    if k == 0:
        # ⟨ φ_i dx_j, d φ_I ⟩ = ∫ φ_i Γ(x_j, φ_I) dμ
        # Shape: (n, n1), (n, d, n0), (n) -> (n1, d, n0)
        # p: point index, i: output coeff index (φ_i), j: coord index, I: input coeff index (φ_I)
        d0_w = integrate("pi,pjI,p->ijI", u[:, :n1], gamma_mixed, measure)
        n0 = gamma_mixed.shape[2]
        return d0_w.reshape(n1 * d, n0)

    # children[J', r] is the index of J' \ {j'_r} among the k-form basis elements.
    idx_k, idx_kp1, children, signs = kp1_children_and_signs(d, k)
    Ck, Ckp1 = idx_k.shape[0], idx_kp1.shape[0]

    # Integrate all products φ_I Γ(x_a, φ_i) det(Γ(x_K, x_J)) at once, for single
    # coordinates a and k-form indices K. Every term of the Laplace expansion is an
    # entry of this array, which is much faster than expanding at each point.
    # Shape: (n), (n, n1), (n, d, n1), (n, Ck, Ck) -> (n1, d, Ck, n1, Ck)
    # p: point index, I: output coeff, a: coordinate, K: k-form index, i, J: input indices
    products = integrate(
        "p,pI,pai,pKJ->IaKiJ",
        measure, u[:, :n1], gamma_mixed[:, :, :n1], compound_matrices_k,
    )

    # ⟨ d(φ_i dx_J), φ_I dx_{J'} ⟩ = ∑_r (-1)^r products[I, j'_r, J' \ {j'_r}, i, J]
    # Shape: (n1, Ckp1, k+1, n1, Ck), (k+1) -> (n1, Ckp1, n1, Ck)
    terms = products[:, indices(idx_kp1, u), indices(children, u)]
    d_w = contract("ILriJ,r->ILiJ", terms, asarray(signs.copy(), u))
    return d_w.reshape(n1 * Ckp1, n1 * Ck)

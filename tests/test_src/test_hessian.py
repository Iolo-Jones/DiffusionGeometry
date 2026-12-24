import numpy as np
from tests.helpers import sample_indices

from diffusion_geometry.utils.basis_utils import get_symmetric_basis_indices


def test_hessian_02_sym_weak_matrix(setup_geom):
    """⟨H(φ_I), φ_i dx_j ⊗ dx_k⟩ = ∫ φ_i H(φ_I)(∇x_j, ∇x_k) dμ, counted twice off the diagonal."""
    dg = setup_geom
    u, x, cdc = dg.function_basis, dg.immersion_coords, dg.triple.cdc
    regularise = dg.triple.regularise
    iterated = cdc(x, regularise(cdc(x, u)))  # Γ(x_j, Γ(x_k, φ_I))
    third = cdc(regularise(cdc(x, x)), u)
    hessian = regularise(0.5 * (iterated + iterated.swapaxes(1, 2) - third))
    for s, (j, k) in enumerate(get_symmetric_basis_indices(dg.dim)):
        np.testing.assert_allclose(dg.cache.hessian_functions[:, s], hessian[:, j, k], atol=1e-10)
        expected = (1 + (j != k)) * np.einsum(
            "p,pi,pI->iI", dg.measure, u[:, : dg.n_coefficients], hessian[:, j, k]
        )
        rows = slice(s, None, dg.tensor02sym_space.component_dim)
        np.testing.assert_allclose(dg.hessian.weak[rows], expected, atol=1e-10)


def test_hessian_02_sym_matrix(setup_geom):
    dg = setup_geom
    # backend = dg.backend

    hessian_sym_02_weak = dg.hessian.weak
    G_sym_02 = dg.tensor02sym_space.gram
    hessian_sym_02_computed = dg.tensor02sym_space.gram_inv @ hessian_sym_02_weak

    # Select subset of rows/cols to compare the strong vs weak relation
    n1 = dg.n_coefficients
    d_sym = len(get_symmetric_basis_indices(dg.dim))
    i_sel = sample_indices(n1)
    s_sel = sample_indices(d_sym)
    I_sel = sample_indices(dg.n_function_basis)
    rows_idx = (i_sel[:, None] * d_sym + s_sel[None, :]).reshape(-1)

    lhs = (G_sym_02 @ hessian_sym_02_computed)[np.ix_(rows_idx, I_sel)]
    rhs = hessian_sym_02_weak[np.ix_(rows_idx, I_sel)]
    assert np.allclose(lhs, rhs)

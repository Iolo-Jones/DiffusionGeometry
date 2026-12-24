import numpy as np


def spaces(dg):
    yield dg.function_space, dg.function_basis, np.ones((dg.n, 1, 1))
    u = dg.function_basis[:, : dg.n_coefficients]
    for k in range(1, dg.dim + 1):
        yield dg.form_space(k), u, dg.cache.gamma_coords_compound(k)
    yield dg.vector_field_space, u, dg.cache.gamma_coords
    yield dg.tensor02_space, u, dg.tensor02_space.cdc_components
    yield dg.tensor02sym_space, u, dg.tensor02sym_space.cdc_components


def test_gram_is_the_integrated_metric(setup_geom):
    """⟨φ_i e_a, φ_I e_b⟩ = ∫ φ_i φ_I g(e_a, e_b) dμ in every space."""
    dg = setup_geom
    for space, u, metric in spaces(dg):
        expected = sum(
            mass * np.kron(np.outer(values, values), g)
            for mass, values, g in zip(dg.measure, u, metric)
        )
        np.testing.assert_allclose(space.gram, expected, atol=1e-10)


def test_metric_apply_contracts_the_components(setup_geom):
    dg = setup_geom
    rng = np.random.default_rng(0)
    for space, u, metric in spaces(dg):
        if space is dg.function_space:
            continue
        a, b = rng.normal(size=(2, space.dim))
        a_values, b_values = (u @ x.reshape(u.shape[1], -1) for x in (a, b))
        pointwise = np.array([x @ g @ y for x, g, y in zip(a_values, metric, b_values)])
        expected = dg.triple.regularise(pointwise)
        np.testing.assert_allclose(space.metric_apply(a, b), expected, atol=1e-10)

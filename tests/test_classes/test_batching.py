import pytest
import numpy as np

from diffusion_geometry import DiffusionGeometry


def test_metric_batching(setup_geom):
    dg = setup_geom
    # Create two arbitrary vectors in vector field space
    v1_coeffs = np.random.randn(dg.vector_field_space.dim)
    v2_coeffs = np.random.randn(dg.vector_field_space.dim)

    v1 = dg.vector_field_space.wrap(v1_coeffs)
    v2 = dg.vector_field_space.wrap(v2_coeffs)

    # 1. Matching batch shapes () and ()
    # Should work fine
    res = dg.g(v1, v2)
    assert res.shape == (dg.n,)

    # 2. Matching batch shapes (B,) and (B,)
    B = 5
    v1_batch = dg.vector_field_space.wrap(
        np.broadcast_to(v1_coeffs, (B, len(v1_coeffs)))
    )
    v2_batch = dg.vector_field_space.wrap(
        np.broadcast_to(v2_coeffs, (B, len(v2_coeffs)))
    )

    res_batch = dg.g(v1_batch, v2_batch)
    assert res_batch.shape == (B, dg.n)

    # 3. Mismatching batch shapes (B,) and (B+1,)
    v3_batch = dg.vector_field_space.wrap(
        np.broadcast_to(v2_coeffs, (B + 1, len(v2_coeffs)))
    )
    with pytest.raises(AssertionError, match="not compatible"):
        dg.g(v1_batch, v3_batch)

    # 4. Mismatching batch shapes () and (B,)
    # If broadcasting is supported, this should work.
    res_broadcast = dg.g(v1, v2_batch)
    assert res_broadcast.shape == (B, dg.n)


def test_inner_product_batching(setup_geom):
    dg = setup_geom
    f1_coeffs = np.random.randn(dg.function_space.dim)
    f2_coeffs = np.random.randn(dg.function_space.dim)

    f1 = dg.function_space.wrap(f1_coeffs)
    f2 = dg.function_space.wrap(f2_coeffs)

    # 1. Matching
    res = dg.inner(f1, f2)
    assert isinstance(res, float)

    # 2. Matching batched
    B = 3
    f1_batch = dg.function_space.wrap(
        np.broadcast_to(f1_coeffs, (B, len(f1_coeffs))))
    f2_batch = dg.function_space.wrap(
        np.broadcast_to(f2_coeffs, (B, len(f2_coeffs))))

    res_batch = dg.inner(f1_batch, f2_batch)
    assert res_batch.shape == (B,)

    # 3. Mismatch
    f3_batch = dg.function_space.wrap(
        np.broadcast_to(f2_coeffs, (B + 1, len(f2_coeffs)))
    )
    with pytest.raises(AssertionError, match="not compatible"):
        dg.inner(f1_batch, f3_batch)


def test_bilinear_operator_batching(setup_geom):
    dg = setup_geom
    # Lie bracket is bilinear: [X, Y]
    X_coeffs = np.random.randn(dg.vector_field_space.dim)
    Y_coeffs = np.random.randn(dg.vector_field_space.dim)

    X = dg.vector_field_space.wrap(X_coeffs)
    Y = dg.vector_field_space.wrap(Y_coeffs)

    # 1. Matching
    res = dg.lie_bracket(X, Y)
    assert res.space == dg.vector_field_space
    assert res.batch_shape == ()

    # 2. Matching batched
    B = 4
    X_batch = dg.vector_field_space.wrap(
        np.broadcast_to(X_coeffs, (B, len(X_coeffs))))
    Y_batch = dg.vector_field_space.wrap(
        np.broadcast_to(Y_coeffs, (B, len(Y_coeffs))))

    res_batch = dg.lie_bracket(X_batch, Y_batch)
    assert res_batch.batch_shape == (B,)

    # 3. Mismatch
    Y_mismatch = dg.vector_field_space.wrap(
        np.broadcast_to(Y_coeffs, (B + 1, len(Y_coeffs)))
    )
    with pytest.raises(AssertionError, match="Batch shape mismatch"):
        dg.lie_bracket(X_batch, Y_mismatch)


@pytest.mark.parametrize("method", ["diffusion", "bandlimit", "none"])
def test_regularised_pairings_match_single_tensors(method):
    x = np.random.default_rng(0).normal(size=(60, 3))
    dg = DiffusionGeometry.from_point_cloud(
        x, knn_kernel=12, n_function_basis=10, regularisation_method=method
    )
    X = dg.vector_field(np.stack([x, 2 * x, x**2]))
    T = X.levi_civita()
    for i in range(3):
        np.testing.assert_allclose(dg.g(X, X)[i], dg.g(X[i], X[i]))
        np.testing.assert_allclose(X.flat()(X)[i], X[i].flat()(X[i]))
        np.testing.assert_allclose(T.pointwise_norm()[i], T[i].pointwise_norm())
        np.testing.assert_allclose(T(X, X)[i], T[i](X[i], X[i]))


def test_empty_batches_have_pointwise_values(setup_geom):
    # For example, when no eigenvalue passes a test.
    dg = setup_geom
    for space in (dg.function_space, dg.vector_field_space, dg.tensor02_space):
        empty = space.zeros((0,))
        assert empty.to_pointwise_basis().shape == (0, dg.n * space.component_dim)
        assert (empty * dg.function(np.ones(dg.n))).coeffs.shape == (0, space.dim)

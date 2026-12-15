import numpy as np
import pytest
from scipy import sparse

from diffusion_geometry import DiffusionGeometry, IndexMap, SparseWalk


def geometry(n, basis=None, measure="uniform"):
    points = np.arange(n)
    return DiffusionGeometry.from_graph_kernel(
        edge_index=np.stack([points, points]),
        kernel=np.ones(n),
        immersion_coords=points[:, None],
        function_basis=None if basis is None else np.asarray(basis, dtype=float),
        measure=measure,
    )


def test_many_to_one_operator_and_adjoint():
    x, y = geometry(3), geometry(2)
    f = IndexMap(x, y, [0, 0, 1])
    op = f.function_pullback()
    assert op.domain == y.function_space and op.codomain == x.function_space
    data = np.array([[4.0, 7.0], [8.0, 0.0]])
    np.testing.assert_allclose(op(y.function_space.wrap(data)).coeffs, data[:, f.indices])
    np.testing.assert_allclose(op.adjoint.matrix @ [1, 5, 9], [4, 6])
    assert f.trial_compression_bound() == pytest.approx(4 / 3)


def test_inclusion_and_composition_on_full_bases():
    x, y, z = geometry(2), geometry(3), geometry(2)
    f = IndexMap(x, y, [2, 0])
    g = IndexMap(y, z, [1, 0, 0])
    h = IndexMap(x, z, g.indices[f.indices])
    np.testing.assert_allclose(
        (f.function_pullback() @ g.function_pullback()).matrix,
        h.function_pullback().matrix,
    )
    assert f.trial_compression_bound() == pytest.approx(3 / 2)


def test_projection_can_break_composition():
    x = geometry(2)
    y = geometry(2, basis=[[1], [1]])
    f = IndexMap(x, y, [0, 1])
    g = IndexMap(y, x, [0, 1])
    projected = f.function_pullback() @ g.function_pullback()
    np.testing.assert_allclose(projected.matrix, np.full((2, 2), 0.5))
    np.testing.assert_allclose(IndexMap(x, x, [0, 1]).function_pullback().matrix, np.eye(2))
    concentrated = IndexMap(x, y, [0, 0])
    assert concentrated.trial_compression_bound() == pytest.approx(1)
    assert concentrated.compression_bound() == 2


def test_redundant_trials_preserve_values_and_weighted_adjoint():
    x = geometry(2, [[1, 1, 0], [0, 0, 1]], measure=[2, 3])
    y = geometry(2, [[1, 0, 1], [0, 1, 1]], measure=[1, 1])
    f = IndexMap(x, y, [1, 0])
    op = f.function_pullback()
    np.testing.assert_allclose(
        x.function_basis @ op.matrix, y.function_basis[f.indices], atol=1e-12
    )
    np.testing.assert_allclose(
        op.matrix.T @ x.function_space.gram,
        y.function_space.gram @ op.adjoint.matrix, atol=1e-12,
    )
    assert f.trial_compression_bound() == pytest.approx(3)


def test_projected_descent_is_weaker_than_full_descent():
    y = geometry(2, measure=[0, 1])
    f = IndexMap(geometry(2), y, [0, 0])
    assert np.isinf(f.trial_compression_bound())
    with pytest.raises(ValueError, match="null"):
        f.function_pullback()
    # Restricting the output to mean-zero functions annihilates the image.
    g = IndexMap(geometry(2, [[1], [-1]]), y, [0, 0])
    np.testing.assert_array_equal(g.function_pullback().matrix, [[0, 0]])
    assert np.isinf(g.trial_compression_bound())


def test_compression_distinguishes_small_mass_from_null_mass():
    f = IndexMap(geometry(1), geometry(2, measure=[1e-8, 1]), [0])
    assert f.trial_compression_bound() == pytest.approx(1e8)
    np.testing.assert_array_equal(f.function_pullback().matrix, [[1, 0]])


def test_edge_bound_aggregates_neighbours_and_respects_bandwidth():
    x, y = geometry(3), geometry(2)
    source = SparseWalk(sparse.csr_matrix([[0, .4, .6], [1, 0, 0], [1, 0, 0]]))
    target = SparseWalk(sparse.csr_matrix([[0, 1], [1, 0]]), bandwidths=[4, 1])
    f = IndexMap(x, y, [0, 1, 1])
    assert f.edge_stretch_bound(source, target) == pytest.approx(2)
    assert IndexMap(x, y, [0, 0, 0]).edge_stretch_bound(source, target) == 0
    assert np.isinf(f.edge_stretch_bound(source, SparseWalk(sparse.eye(2))))
    with pytest.raises(ValueError, match="size"):
        f.edge_stretch_bound(target, source)

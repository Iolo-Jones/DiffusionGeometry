import numpy as np
import pytest
from scipy import sparse

from diffusion_geometry.core.diffusion.carre_du_champ import carre_du_champ_graph
from diffusion_geometry.core.diffusion.sparse_walk import SparseWalk


def test_path_swap_and_isolated_vertex():
    # Path 0--1--2, deterministic swap 3--4, and isolated 5.
    adjacency = sparse.coo_matrix(
        ([1, 1, 2, 1, 1, 1, 1], ([0, 1, 1, 1, 2, 3, 4], [1, 0, 2, 0, 1, 4, 3])),
        shape=(6, 6),
    )
    walk = SparseWalk(adjacency, adjacency=True)
    f = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint8)
    np.testing.assert_allclose(walk.gamma(f, f), [0.5, 0.5, 0.5, 2, 2, 0])
    centred = walk.gamma(f, f, use_mean_centres=True)
    np.testing.assert_allclose(centred, [0, 0.5, 0, 0, 0, 0])
    np.testing.assert_allclose(walk.gamma(f, np.ones(6)), 0)


@pytest.mark.parametrize("centred", [False, True])
def test_asymmetric_triangle_matches_dense_and_edge_list(centred):
    p = np.array([[0, .75, .25], [.2, 0, .8], [.1, .6, .3]])
    rho = np.array([.5, 1., 2.])
    walk = SparseWalk(sparse.csc_matrix(p), bandwidths=rho)
    f = np.arange(12.0).reshape(3, 2, 2).swapaxes(1, 2)
    h = np.array([[1., 0.], [1., -1.], [0., 1.]])
    actual = walk.gamma(f, h, use_mean_centres=centred)
    expected = np.zeros((3, 2, 2, 2))
    for i, row in enumerate(p):
        a = np.tensordot(row, f, axes=1) if centred else f[i]
        b = row @ h if centred else h[i]
        for j, weight in enumerate(row):
            expected[i] += weight * np.multiply.outer(f[j] - a, h[j] - b) / (2 * rho[i])
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    i, j = np.nonzero(p)
    edge_result = carre_du_champ_graph(f, h, p[i, j], np.array([j, i]), rho, centred)
    np.testing.assert_allclose(actual, edge_result, atol=1e-14)
    rows = [2, 0, 2]
    selected = walk.gamma(f, h, rows=rows, use_mean_centres=centred)
    np.testing.assert_allclose(selected, actual[rows])
    assert walk.gamma(f, h, rows=[]).shape == (0, 2, 2, 2)


@pytest.mark.parametrize("rows", [[-1], [2], [True], [0.5], [[1]]])
def test_invalid_rows(rows):
    walk = SparseWalk(sparse.eye(2))
    with pytest.raises(ValueError):
        walk.gamma(np.ones(2), np.ones(2), rows=rows)


@pytest.mark.parametrize("p", [
    [[0., 1.], [0., 0.]], [[0., 2.], [1., 0.]], [[1.], [1.]],
    [[-1., 2.], [1., 0.]], [[np.nan, 0.], [1., 0.]],
])
def test_invalid_transition(p):
    with pytest.raises(ValueError):
        SparseWalk(sparse.csr_matrix(p))


def test_invalid_input_shapes_and_bandwidths():
    with pytest.raises(ValueError):
        SparseWalk(sparse.eye(2), bandwidths=[1, 0])
    with pytest.raises(ValueError):
        SparseWalk(sparse.eye(2)).gamma(np.ones(2), np.ones(3))


@pytest.mark.parametrize("centred", [False, True])
def test_unsorted_and_parallel_edges(centred):
    # Unsorted edges, including two parallel steps from 0 to 1.
    edges = np.array([[0, 1, 0, 1], [1, 0, 0, 0]])
    weights = np.array([1., .25, .5, .25])
    f = np.array([255, 0], dtype=np.uint8)
    walk = SparseWalk(sparse.csr_matrix([[.5, .5], [1, 0]]))
    expected = walk.gamma(f, f, use_mean_centres=centred)
    actual = carre_du_champ_graph(f, f, weights, edges, use_mean_centres=centred)
    np.testing.assert_allclose(actual, expected)
    selected = walk.gamma(f, f, rows=[1, 0, 0], use_mean_centres=centred)
    np.testing.assert_allclose(selected, expected[[1, 0, 0]])
    selected = carre_du_champ_graph(
        f, f, weights, edges, use_mean_centres=centred, rows=np.array([1, 0, 0])
    )
    np.testing.assert_allclose(selected, expected[[1, 0, 0]])

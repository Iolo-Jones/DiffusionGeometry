import numpy as np
import pytest
from scipy import sparse

from diffusion_geometry import DiffusionGeometry, SparseWalk
from diffusion_geometry.graph_complex import GraphComplex


def test_weighted_triangle_with_loop_and_isolate():
    a = sparse.csr_matrix([[1, 2, 1, 0], [2, 0, 3, 0], [1, 3, 0, 0], [0, 0, 0, 0]])
    graph = GraphComplex.from_adjacency(a)
    np.testing.assert_array_equal(graph.edges, [[0, 1], [0, 2], [1, 2]])
    np.testing.assert_array_equal(graph.triangles, [[0, 1, 2]])
    np.testing.assert_allclose(graph.weights[0], np.array([4, 5, 4, 1]) / 14)
    np.testing.assert_allclose(graph.weights[1], np.array([2, 2, 1, 1, 3, 3]) / 28)
    np.testing.assert_allclose(graph.weights[2], np.array([2/4, 6/5, 3/4]) / 56)
    walk = SparseWalk(a, adjacency=True)
    f = np.arange(4.0)
    np.testing.assert_allclose(graph.laplacian(0) @ f, -walk.generator(f))
    np.testing.assert_allclose(
        graph.weights[1] @ (graph.d(0) @ f)**2,
        graph.weights[0] @ walk.gamma(f, f),
    )
    assert (graph.d(1) @ graph.d(0)).nnz == 0
    for k in (0, 1):
        d = graph.d(k)
        delta = graph.codifferential(k + 1)
        assert sparse.isspmatrix_csr(d) and sparse.isspmatrix_csr(delta)
        np.testing.assert_allclose(
            graph.weights[k][:, None] * delta.toarray(),
            d.T.toarray() * graph.weights[k + 1],
        )
    for k in (0, 1, 2):
        lap = graph.laplacian(k)
        assert sparse.isspmatrix_csr(lap)
        weak = graph.weights[k][:, None] * lap.toarray()
        np.testing.assert_allclose(weak, weak.T, atol=1e-14)
        assert np.min(np.linalg.eigvalsh(weak)) >= -1e-14


def test_triangle_circulation_and_symmetric_harmonic_modes():
    adjacency = sparse.csr_matrix(np.ones((3, 3)) - np.eye(3))
    graph = GraphComplex.from_adjacency(adjacency)
    # Unit circulation around 0 -> 1 -> 2 -> 0.
    cycle = np.array([1., -1., -1., 1., 1., -1.])
    np.testing.assert_allclose(graph.d(1) @ cycle, [6, 6, 6])
    np.testing.assert_allclose(graph.laplacian(1) @ cycle, 4.5 * cycle)
    alpha = np.arange(6.)
    anti, sym = graph.split_edges(alpha)
    np.testing.assert_allclose(anti + sym, alpha)
    np.testing.assert_allclose((anti * graph.weights[1]) @ sym, 0, atol=1e-14)
    np.testing.assert_allclose(graph.laplacian(1) @ sym, 0, atol=1e-14)
    assert np.linalg.matrix_rank(graph.laplacian(1).toarray()) == 3


def test_unfilled_cycle_adds_one_harmonic_mode():
    a = sparse.csr_matrix([[0, 1, 0, 1], [1, 0, 1, 0],
                           [0, 1, 0, 1], [1, 0, 1, 0]])
    graph = GraphComplex.from_adjacency(a)
    assert graph.d(1).shape == (0, 8)
    assert graph.laplacian(2).shape == (0, 0)
    assert 8 - np.linalg.matrix_rank(graph.laplacian(1).toarray()) == 4 + 1


@pytest.mark.parametrize("closed", [False, True])
def test_exact_and_weak_energies_on_path_and_triangle(closed):
    a = sparse.csr_matrix([[0, 1, int(closed)], [1, 0, 1], [int(closed), 1, 0]])
    exact = GraphComplex.from_adjacency(a)
    weak = DiffusionGeometry.from_edges(np.stack(a.nonzero()), measure=exact.weights[0])
    # Trial e_i de_j has value e_i(x)(e_j(y) - e_j(x)) on edge (x,y).
    x, y = exact.directed_edges.T
    e = np.eye(3)
    synthesis = (e[x, :, None] * (e[y] - e[x])[:, None, :]).reshape(len(x), 9)

    def gram(values, k):
        return values.T @ (exact.weights[k][:, None] * values)

    np.testing.assert_allclose(gram(synthesis, 1), weak.form_space(1).gram)
    down = gram(exact.codifferential(1) @ synthesis, 0)
    np.testing.assert_allclose(down, weak.down_laplacian(1).weak, atol=1e-13)
    up = gram(exact.d(1) @ synthesis, 2)
    formal = weak.up_laplacian(1).weak
    if closed:
        np.testing.assert_allclose(up, formal, atol=1e-13)
    else:
        # e_0 de_2 represents zero, yet its formal derivative sees the open wedge.
        np.testing.assert_array_equal(synthesis[:, 2], 0)
        np.testing.assert_array_equal(up, 0)
        assert formal[2, 2] == pytest.approx(1/32)


def test_balance_uses_the_scaled_rates():
    walk = SparseWalk(sparse.csr_matrix([[0, 1], [1, 0]]), bandwidths=[1, 2])
    with pytest.raises(ValueError, match="balance"):
        GraphComplex(walk, measure=[1, 1])
    graph = GraphComplex(walk, measure=[1, 2])
    np.testing.assert_allclose(graph.weights[1], [.5, .5])
    np.testing.assert_allclose(graph.laplacian(0).toarray(), [[1, -1], [-.5, .5]])


def test_invalid_inputs_and_empty_edge_space():
    with pytest.raises(ValueError, match="symmetric"):
        GraphComplex.from_adjacency(sparse.csr_matrix([[0, 1], [2, 0]]))
    with pytest.raises(ValueError, match="positive"):
        GraphComplex(SparseWalk(sparse.eye(2)), measure=[1, 0])
    graph = GraphComplex.from_adjacency(sparse.eye(3))
    assert graph.d(0).shape == (0, 3)
    assert graph.laplacian(0).nnz == 0
    assert graph.laplacian(1).shape == (0, 0)
    with pytest.raises(ValueError):
        graph.d(2)
    with pytest.raises(ValueError):
        graph.codifferential(0)
    with pytest.raises(ValueError):
        graph.laplacian(3)


def test_stored_zeros_are_not_edges():
    a = sparse.coo_matrix(([0.0], ([0], [1])), shape=(2, 2))
    graph = GraphComplex.from_adjacency(a)
    assert graph.edges.shape == (0, 2)
    np.testing.assert_allclose(graph.weights[0], [0.5, 0.5])


def test_repeated_integer_weights_do_not_overflow():
    weights = np.array([200, 200, 144], dtype=np.uint8)
    a = sparse.coo_matrix((weights, ([0, 0, 0], [1, 1, 2])), shape=(3, 3))
    walk = SparseWalk(a, adjacency=True)
    np.testing.assert_allclose(walk.generator([0.0, 0.0, 1.0], rows=[0]), [144 / 544])


def test_repeated_entries_leave_the_input_unchanged():
    a = sparse.csr_matrix((np.array([1.0, 2.0, 3.0]), [1, 1, 0], [0, 2, 3]), shape=(2, 2))
    SparseWalk(a, adjacency=True)
    np.testing.assert_array_equal(a.data, [1, 2, 3])
    np.testing.assert_array_equal(a.indices, [1, 1, 0])

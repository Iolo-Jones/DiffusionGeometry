from itertools import product

import numpy as np
import pytest
from scipy import sparse

from diffusion_geometry import GraphComplex


def test_all_triangle_maps_commute_with_differentiation():
    triangle = GraphComplex.from_adjacency(sparse.csr_matrix(np.ones((3, 3)) - np.eye(3)))
    for indices in product(range(3), repeat=3):
        pulls = triangle.pullback_matrices(triangle, indices)
        for degree in (0, 1):
            d = triangle.d(degree)
            assert (d @ pulls[degree] - pulls[degree + 1] @ d).nnz == 0
        if len(set(indices)) < 3:
            assert pulls[2].nnz == 0
    _, _, flip = triangle.pullback_matrices(triangle, [1, 0, 2])
    np.testing.assert_array_equal(flip @ [2, 3, 4], [-3, -2, -4])


def test_inclusion_and_forbidden_edge():
    path = GraphComplex.from_adjacency(sparse.diags([1., 1.], [-1, 1], shape=(3, 3)))
    segment = GraphComplex.from_adjacency(sparse.csr_matrix([[0, 1], [1, 0]]))
    f, g, h = segment.pullback_matrices(path, [2, 1])
    assert (segment.d(0) @ f - g @ path.d(0)).nnz == 0
    assert h.shape == (0, 0)
    with pytest.raises(ValueError, match="missing"):
        segment.pullback_matrices(path, [0, 2])


def test_permutation_of_several_weighted_triangles():
    adjacency = sparse.csr_matrix([[0, 1, 2, 3], [1, 0, 4, 5], [2, 4, 0, 6], [3, 5, 6, 0]])
    graph = GraphComplex.from_adjacency(adjacency)
    pulls = graph.pullback_matrices(graph, [2, 0, 3, 1])
    for degree in (0, 1):
        d = graph.d(degree)
        assert (d @ pulls[degree] - pulls[degree + 1] @ d).nnz == 0
    # At vertex 0 of (0, 1, 2) the two outgoing rates are 1/12 and 2/12.
    assert graph.weights[2][0] == pytest.approx((6 / 42) * (1 / 12) * (2 / 12))

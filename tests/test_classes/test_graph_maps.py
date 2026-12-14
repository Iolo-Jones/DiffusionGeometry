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

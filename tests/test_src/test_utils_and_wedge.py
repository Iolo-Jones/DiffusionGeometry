from itertools import combinations

import numpy as np
import pytest

from diffusion_geometry.utils.basis_utils import (
    get_wedge_basis_indices,
    kp1_children_and_signs,
)
from diffusion_geometry.core import compound_matrix


def test_get_wedge_basis_indices_content():
    d, k = 4, 2
    idx = get_wedge_basis_indices(d, k)
    from itertools import combinations as cmb

    expected = np.array(list(cmb(range(d), k)))
    assert idx.shape == (len(expected), k)
    assert np.array_equal(idx, expected)


def testkp1_children_and_signs_semantics():
    d, k = 4, 2
    idx_k, idx_kp1, children, signs = kp1_children_and_signs(d, k)
    assert np.array_equal(signs, (-1) ** np.arange(k + 1))
    mapping = {tuple(t): i for i, t in enumerate(map(tuple, idx_k))}
    for Jp_idx, Jp in enumerate(idx_kp1):
        for r in range(k + 1):
            child = tuple([Jp[c] for c in range(k + 1) if c != r])
            assert children[Jp_idx, r] == mapping[child]

@pytest.mark.parametrize(
    "d, e, k", [(3, 3, 0), (3, 3, 1), (3, 3, 2), (3, 3, 3), (5, 4, 3), (6, 6, 4)]
)
def test_compound_matrix_contains_every_minor(d, e, k):
    gamma = np.random.default_rng(7).normal(size=(3, d, e))
    compound = compound_matrix(gamma, k)
    rows, cols = list(combinations(range(d), k)), list(combinations(range(e), k))
    assert compound.shape == (3, len(rows), len(cols))
    for a, J in enumerate(rows):
        for b, K in enumerate(cols):
            minors = np.linalg.det(gamma[:, J][:, :, K])
            np.testing.assert_allclose(compound[:, a, b], minors, atol=1e-12)

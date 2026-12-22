import numpy as np
from scipy.sparse import csr_matrix

from diffusion_geometry import SparseWalk


def test_swap_curvature_and_rates():
    walk = SparseWalk(csr_matrix([[0, 1], [1, 0]]), bandwidths=[2, 2])
    f = np.array([3, 0], dtype=np.uint8)
    np.testing.assert_allclose(walk.generator(f), [-1.5, 1.5])
    np.testing.assert_allclose(walk.gamma2(f), walk.gamma(f, f))
    np.testing.assert_allclose(walk.edge_rates().toarray(), [[0, .25], [.25, 0]])


def test_iterated_pairing_matches_product_identity():
    p = np.array([[.25, .75, 0], [.2, 0, .8], [0, 0, 1]])
    rho = np.array([.5, 1, 3])
    walk = SparseWalk(csr_matrix(p), bandwidths=rho)
    generator = (p - np.eye(3)) / rho[:, None]

    def gamma(f, h):
        return (generator @ (f*h) - f*(generator @ h) - h*(generator @ f)) / 2

    f, h = np.array([1., 3., 2.]), np.array([-1., 0., 4.])
    expected = (generator @ gamma(f, h)
                - gamma(generator @ f, h) - gamma(f, generator @ h)) / 2
    for rows in ([2, 1, 1, 0], [0], []):
        np.testing.assert_allclose(walk.gamma2(f, h, rows=rows), expected[rows])
    np.testing.assert_allclose(walk.gamma2(np.ones(3)), 0)

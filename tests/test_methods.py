"""Methods built on the package, checked against exact solutions."""

import numpy as np
import pytest
from scipy.linalg import expm

from diffusion_geometry import DiffusionGeometry


def test_differential_equations_match_the_matrix_exponential():
    from methods.pde import solve_differential_operator

    x = np.random.default_rng(0).uniform(-1, 1, (300, 2))
    dg = DiffusionGeometry.from_point_cloud(x, n_function_basis=20)
    f = dg.function(np.exp(-5 * (x**2).sum(1)))
    rotation = dg.vector_field(np.stack((-x[:, 1], x[:, 0]), axis=1))
    times = np.array([0, 0.1, 0.5])
    for operator in (-dg.laplacian(0), rotation.operator):
        expected = [expm(t * operator.matrix) @ f.coeffs for t in times]
        found = solve_differential_operator(operator, f, times)
        np.testing.assert_allclose(found.coeffs, expected, atol=1e-8)


@pytest.mark.parametrize("reg", [False, True])
def test_geodesic_distance_on_a_circle(reg):
    pytest.importorskip("cvxpy")
    from methods.geodesics import geodesic_distances_function

    angle = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    circle = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    dg = DiffusionGeometry.from_point_cloud(circle, n_function_basis=20)
    distance, _ = geodesic_distances_function(dg, 0, reg=reg)
    np.testing.assert_allclose(distance, np.minimum(angle, 2 * np.pi - angle), atol=0.3)

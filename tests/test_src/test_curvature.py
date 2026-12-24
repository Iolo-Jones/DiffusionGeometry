"""Curvature on spheres, tori and planes, where it is known exactly."""

import numpy as np
import pytest

from diffusion_geometry import DiffusionGeometry, VectorField
from methods.curvature import scalar_curvature, second_fundamental_form, tangent_frame


def _sectional_curvature(points, X, Y):
    dg = DiffusionGeometry.from_point_cloud(points, n_function_basis=50)
    X = VectorField.from_pointwise_basis(X, dg)
    Y = VectorField.from_pointwise_basis(Y, dg)
    return np.asarray(dg.sectional_curvature(X, Y)).ravel()


def test_sectional_curvature_of_the_unit_sphere_is_one():
    n = 500
    i = np.arange(n)
    z = 1 - (2 * i + 1) / n
    r = np.sqrt(1 - z**2)
    phi = np.pi * (3 - np.sqrt(5)) * i
    points = np.column_stack([r * np.cos(phi), r * np.sin(phi), z])
    e_phi = np.column_stack([-np.sin(phi), np.cos(phi), np.zeros(n)])
    e_theta = np.cross(e_phi, points)

    K = _sectional_curvature(points, e_theta, e_phi)
    assert abs(np.median(K) - 1) < 0.2


def test_sectional_curvature_of_a_torus_has_the_right_sign():
    R, r = 2.0, 0.7
    theta, phi = np.meshgrid(
        np.linspace(0, 2 * np.pi, 20, endpoint=False),
        np.linspace(0, 2 * np.pi, 40, endpoint=False),
        indexing="ij",
    )
    theta, phi = theta.ravel(), phi.ravel()
    rho = R + r * np.cos(theta)
    points = np.column_stack([rho * np.cos(phi), rho * np.sin(phi), r * np.sin(theta)])
    e_theta = np.column_stack(
        [-np.sin(theta) * np.cos(phi), -np.sin(theta) * np.sin(phi), np.cos(theta)]
    )
    e_phi = np.column_stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)])

    K = _sectional_curvature(points, e_theta, e_phi)
    exact = np.cos(theta) / (r * rho)
    assert np.corrcoef(K, exact)[0, 1] > 0.95
    # Positive on the outside, negative on the inside.
    assert np.median(K[np.cos(theta) > 0.5]) > 0
    assert np.median(K[np.cos(theta) < -0.5]) < 0


def _random_sphere(n, dim):
    x = np.random.default_rng(0).standard_normal((n, dim + 1))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.mark.parametrize("d, tolerance", [(2, 0.5), (3, 1.5)])
def test_scalar_curvature_of_a_random_sphere(d, tolerance):
    # Each of the d(d - 1) ordered pairs of directions contributes one.
    dg = DiffusionGeometry.from_point_cloud(_random_sphere(2000, d), n_function_basis=30)
    assert np.median(abs(scalar_curvature(dg, d) - d * (d - 1))) < tolerance


def test_scalar_curvature_of_a_random_torus():
    theta, phi = np.random.default_rng(0).uniform(0, 2 * np.pi, (2, 1000))
    rho = 2 + np.cos(theta)
    points = np.column_stack([rho * np.cos(phi), rho * np.sin(phi), np.sin(theta)])
    exact = 2 * np.cos(theta) / rho
    dg = DiffusionGeometry.from_point_cloud(points, n_function_basis=30)
    S = scalar_curvature(dg, 2)
    assert np.corrcoef(S, exact)[0, 1] > 0.9
    assert np.median(abs(S - exact)) < 0.4


def test_second_fundamental_form_of_a_plane_vanishes():
    st = np.random.default_rng(0).uniform(-1, 1, (300, 2))
    points = st @ np.array([[1, 2, 2], [2, 1, -2]]) / 3
    dg = DiffusionGeometry.from_point_cloud(points, n_function_basis=30)
    np.testing.assert_allclose(second_fundamental_form(dg, 2), 0, atol=1e-10)


def test_second_fundamental_form_is_symmetric_and_normal():
    points = np.random.default_rng(0).standard_normal((120, 5))
    dg = DiffusionGeometry.from_point_cloud(points, n_function_basis=30)
    frame, alpha = tangent_frame(dg, 3), second_fundamental_form(dg, 3)
    np.testing.assert_allclose(frame.swapaxes(1, 2) @ frame, [np.eye(3)] * 120, atol=1e-12)
    np.testing.assert_allclose(alpha, alpha.swapaxes(1, 2), atol=1e-12)
    np.testing.assert_allclose(np.einsum("pijk,pkl->pijl", alpha, frame), 0, atol=1e-12)
    with pytest.raises(ValueError, match="between 1 and 5"):
        scalar_curvature(dg, 6)

"""Sectional curvature on surfaces where it is known exactly."""

import numpy as np

from diffusion_geometry import DiffusionGeometry, VectorField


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

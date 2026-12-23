"""Tangent spaces, the tangential carré du champ and curvature by the Gauss equation."""

import numpy as np
import pytest

from diffusion_geometry import DiffusionGeometry, VectorField


def _sphere(n, dim, seed=0):
    x = np.random.default_rng(seed).standard_normal((n, dim + 1))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _torus(n, R=2.0, r=1.0):
    rng = np.random.default_rng(0)
    theta, phi = rng.uniform(0, 2 * np.pi, (2, n))
    rho = R + r * np.cos(theta)
    points = np.column_stack([rho * np.cos(phi), rho * np.sin(phi), r * np.sin(theta)])
    return points, np.cos(theta) / (r * rho)


def _build(points, **kwargs):
    return DiffusionGeometry.from_point_cloud(points, n_function_basis=30, **kwargs)


@pytest.mark.parametrize("tangent_dim, tolerance", [(None, 0.25), (2, 0.12)])
def test_gaussian_curvature_of_a_random_sphere(tangent_dim, tolerance):
    dg = _build(_sphere(1000, 2), tangent_dim=tangent_dim)
    K = dg.scalar_curvature(2) / 2
    assert np.median(abs(K - 1)) < tolerance


@pytest.mark.parametrize("tangent_dim", [None, 2])
def test_gaussian_curvature_of_a_random_torus(tangent_dim):
    points, exact = _torus(1000)
    K = _build(points, tangent_dim=tangent_dim).scalar_curvature(2) / 2
    assert np.corrcoef(K, exact)[0, 1] > 0.9
    assert np.median(abs(K - exact)) < 0.2


def test_curvature_of_a_plane_is_zero():
    st = np.random.default_rng(0).uniform(-1, 1, (300, 2))
    points = st @ np.array([[1, 2, 2], [2, 1, -2]]) / 3
    np.testing.assert_allclose(_build(points).scalar_curvature(2), 0, atol=1e-20)


def test_curvature_of_the_three_sphere():
    dg = _build(_sphere(2000, 3), tangent_dim=3)
    R = dg.gauss_curvature_tensor()
    # Every plane of the unit sphere has curvature 1, so S = 3 · 2.
    assert abs(np.median(dg.scalar_curvature()) - 6) < 1.5
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        assert abs(np.median(R[:, i, j, j, i]) - 1) < 0.3


@pytest.mark.parametrize("dim", [4, 10])  # one and two blocks of coordinates
def test_symmetries_and_traces(dim):
    points = np.random.default_rng(0).standard_normal((120, dim))
    dg = _build(points)
    frame, alpha = dg.tangent_frame(3), dg.second_fundamental_form(3)
    identity = np.tile(np.eye(3), (120, 1, 1))
    np.testing.assert_allclose(frame.swapaxes(1, 2) @ frame, identity, atol=1e-12)
    np.testing.assert_allclose(alpha, alpha.swapaxes(1, 2), atol=1e-12)
    np.testing.assert_allclose(np.einsum("pijk,pkl->pijl", alpha, frame), 0, atol=1e-12)

    # α is the normal part of the coordinate Hessians, scaled as in the paper.
    H = np.einsum("pabk,pai,pbj->pijk", dg.cache.hessian_coords, frame, frame)
    H -= np.einsum("pijk,pkl,pml->pijm", H, frame, frame)
    scale = np.median(np.linalg.eigvalsh(dg.cache.gamma_coords)[:, -3:].mean(1))
    np.testing.assert_allclose(alpha, H / scale**2, atol=1e-10)

    R = dg.gauss_curvature_tensor(3)
    np.testing.assert_allclose(R, -R.swapaxes(1, 2), atol=1e-12)
    np.testing.assert_allclose(R, -R.swapaxes(3, 4), atol=1e-12)
    np.testing.assert_allclose(R, R.transpose(0, 3, 4, 1, 2), atol=1e-12)
    bianchi = R + R.transpose(0, 2, 3, 1, 4) + R.transpose(0, 3, 1, 2, 4)
    np.testing.assert_allclose(bianchi, 0, atol=1e-10)
    trace = dg._regularise(np.einsum("pijji->p", R))
    np.testing.assert_allclose(trace, dg.scalar_curvature(3), atol=1e-10)


def test_tangential_gamma_projects_onto_the_tangent_space():
    points, _ = _torus(400)
    dg = _build(points, tangent_dim=2)
    P, frame = dg.cache.gamma_coords, dg.tangent_frame()
    np.testing.assert_allclose(P, frame @ frame.swapaxes(1, 2), atol=1e-12)
    np.testing.assert_allclose(P @ P, P, atol=1e-12)
    # It keeps the tangent spaces of the original Γ.
    original = _build(points).tangent_frame(2)
    np.testing.assert_allclose(P, original @ original.swapaxes(1, 2), atol=1e-12)
    # The energy of functions uses the same Γ as the gradient.
    gamma = np.einsum("p,pij->ij", dg.measure, dg.cache.gamma_functions)
    np.testing.assert_allclose(dg.laplacian(0).weak, gamma, atol=1e-12)


def test_tangential_gamma_repairs_the_connection():
    points = _sphere(1000, 2)
    e_phi = np.cross([0.0, 0.0, 1.0], points)
    e_phi /= np.linalg.norm(e_phi, axis=1, keepdims=True)

    def error(**kwargs):
        dg = _build(points, **kwargs)
        X = VectorField.from_pointwise_basis(np.cross(e_phi, points), dg)
        Y = VectorField.from_pointwise_basis(e_phi, dg)
        return np.median(abs(np.ravel(dg.sectional_curvature(X, Y)) - 1))

    assert error(tangent_dim=2, rcond=0.2) < 0.7 * error()


def test_points_without_neighbours_have_no_gradient():
    # Vertices 0 and 1 see only themselves, so Γ vanishes there.
    edges = np.array([[0, 1, 1, 3, 2, 4, 3], [0, 1, 2, 2, 3, 3, 4]])
    x = np.arange(5.0)[:, None]
    dg = DiffusionGeometry.from_edges(edges, immersion_coords=x, tangent_dim=1)
    np.testing.assert_allclose(dg.cache.gamma_coords.ravel(), [0, 0, 1, 1, 1])


def test_dimension_is_required_and_checked():
    dg = _build(_sphere(100, 2))
    with pytest.raises(ValueError, match="Give the dimension"):
        dg.scalar_curvature()
    with pytest.raises(ValueError, match="between 1 and 3"):
        dg.scalar_curvature(4)
    with pytest.raises(ValueError, match="tangent_dim=2"):
        _build(_sphere(100, 2), tangent_dim=2).scalar_curvature(1)

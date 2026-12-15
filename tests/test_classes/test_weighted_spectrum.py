"""The same walk defines different weak operators under different masses."""

import numpy as np
import pytest
from diffusion_geometry import DiffusionGeometry


@pytest.mark.parametrize("measure,expected,mean", [
    ("uniform", [0, .75, 2.25], 1.0),
    ("degree", [0, 1, 2], 1.5),
])
def test_path_weak_fit_and_shifted_spectrum(measure, expected, mean):
    edges = np.array([[0, 1, 1, 2], [1, 0, 2, 1]])
    dg = DiffusionGeometry.from_edges(edges, measure=measure)
    op = dg.laplacian(0)
    values, modes = op.spectrum(method="shift_invert", shift=.2)
    np.testing.assert_allclose(values, expected, atol=1e-12)
    np.testing.assert_allclose(values, op.spectrum(eigvals_only=True), atol=1e-12)
    signal = np.array([0., 3., 0.])
    constant = modes.coeffs[0]
    projected = constant * np.dot(constant, dg.measure * signal)
    np.testing.assert_allclose(projected, mean)
    fit = DiffusionGeometry.from_edges(
        edges, measure=measure, function_basis=np.ones((3, 1))
    ).function(signal)
    np.testing.assert_allclose(fit.to_pointwise_basis(), projected)


def test_kernel_basis_starts_with_low_energy_even_for_negative_eigenvalues():
    # The eigenvalues of this walk are 1, 0 and −1.
    neighbours = np.array([[1, 1], [0, 2], [1, 1]])
    for count in (2, 3):
        dg = DiffusionGeometry.from_knn_kernel(
            neighbours, np.full((3, 2), .5), np.arange(3.)[:, None],
            n_function_basis=count, measure="kernel",
        )
        np.testing.assert_allclose(dg.function_basis[:, 0], 1)
        np.testing.assert_allclose(dg.function_space.gram, np.eye(count), atol=1e-12)
        np.testing.assert_allclose(dg.function_basis[1, 1], 0, atol=1e-12)
        dg.laplacian(0)
        assert "gamma_mixed" not in vars(dg.cache)
        assert "gamma_coords" not in vars(dg.cache)


def test_full_basis_accepts_dense_kernel():
    from diffusion_geometry.core import compute_eigenfunction_basis

    kernel = np.array([[2., 1.], [1., 1.]])
    degrees = kernel.sum(axis=1)
    basis = compute_eigenfunction_basis(kernel, degrees, n0=2)
    np.testing.assert_allclose(basis[:, 0], 1)
    gram = basis.T @ (degrees[:, None] * basis) / degrees.sum()
    np.testing.assert_allclose(gram, np.eye(2), atol=1e-14)

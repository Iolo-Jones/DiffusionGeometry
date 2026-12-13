"""The same walk defines different weak operators under different masses."""

import numpy as np
import pytest
from diffusion_geometry import DiffusionGeometry


@pytest.mark.parametrize("measure,expected,mean", [
    ("uniform", [0, .75, 2.25], 1.0),
    ("legacy", [0, 1, 2], 1.5),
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

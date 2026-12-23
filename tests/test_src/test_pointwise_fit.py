"""Weighted pointwise fits, including redundant and truncated bases."""

import numpy as np
import pytest

from diffusion_geometry.core import DiffusionGeometry
from diffusion_geometry.tensors import Function


def geometry(basis, **options):
    return DiffusionGeometry.from_graph_kernel(
        np.array([[0, 1, 2], [0, 1, 2]]),
        np.ones(3),
        np.arange(3.0)[:, None],
        function_basis=np.asarray(basis, dtype=float),
        measure=np.array([0.25, 0.5, 0.25]),
        **options,
    )


def test_constant_coefficients_fit_the_weighted_mean():
    dg = geometry([[1, 0], [1, 1], [1, 2]], n_coefficients=1)
    data = np.array([[0, 1, 2], [2, 0, 0]])
    np.testing.assert_allclose(dg.vector_field(data[..., None]).coeffs, [[1.0], [0.5]])


def test_penalty_shrinks_the_fit_of_a_redundant_basis():
    dg = geometry([[1, 1], [1, 1], [1, 1]])
    data = np.array([[0, 1, 2], [2, 0, 0]])
    fitted = dg.function(data)
    np.testing.assert_allclose(fitted.coeffs, [[0.5, 0.5], [0.25, 0.25]])
    ridge = Function.from_pointwise_basis(data, dg, alpha=2)
    np.testing.assert_allclose(ridge.coeffs, fitted.coeffs / 2)


@pytest.mark.parametrize("rcond, expected", [(0.0025, [1, 0]), (0.002, [1, 1])])
def test_cutoff_is_absolute_and_strict(rcond, expected):
    # The Gram matrix is diag(1, 0.0025), since x - 1 has variance 1/2.
    small = np.sqrt(0.005) * np.array([-1, 0, 1])
    dg = geometry(np.column_stack((np.ones(3), small)), rcond=rcond * (1 + 1e-9))
    np.testing.assert_allclose(dg.function(1 + small).coeffs, expected, atol=1e-12)


def test_fit_is_linear_over_complex_numbers():
    dg = geometry([[1, 0], [1, 1], [1, 2]])
    real, imag = np.array([0.0, 1, 5]), np.array([2.0, 0, 1])
    expected = dg.function(real).coeffs + 1j * dg.function(imag).coeffs
    np.testing.assert_allclose(dg.function(real + 1j * imag).coeffs, expected)

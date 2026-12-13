"""Weighted pointwise fits, including redundant and truncated bases."""

import numpy as np
import pytest

from diffusion_geometry.core import DiffusionGeometry
from diffusion_geometry.tensors import Function
from diffusion_geometry.utils.gram import solve_gram
from diffusion_geometry.utils.basis_conversions import _from_pointwise_basis


def geometry(basis):
    return DiffusionGeometry.from_graph_kernel(
        np.array([[0, 1, 2], [0, 1, 2]]),
        np.ones(3),
        np.arange(3.0)[:, None],
        function_basis=np.asarray(basis, dtype=float),
        measure=np.array([0.25, 0.5, 0.25]),
    )


def test_prefix_fits_constant_by_weighted_mean():
    dg = geometry([[1, 0], [1, 1], [1, 2]])
    data = np.array([[0, 1, 2], [2, 0, 0]])
    coeffs = _from_pointwise_basis(data[..., None], dg.function_space, basis_count=1)
    np.testing.assert_allclose(coeffs, [[1.0], [0.5]])


def test_redundant_function_fit_and_ridge_are_distinct():
    dg = geometry([[1, 1], [1, 1], [1, 1]])
    data = np.array([[0, 1, 2], [2, 0, 0]])
    baseline = dg.function(data)
    ridge = Function.from_pointwise_basis(data, dg, method="tikhonov", alpha=2)
    np.testing.assert_allclose(baseline.coeffs, [[0.5, 0.5], [0.25, 0.25]])
    np.testing.assert_allclose(ridge.coeffs, baseline.coeffs / 2)
    np.testing.assert_allclose(dg.function(data).coeffs, baseline.coeffs)
    with pytest.raises(np.linalg.LinAlgError):
        Function.from_pointwise_basis(data, dg, method="direct")


def test_cutoff_threshold_is_absolute_and_strict():
    gram = np.diag([20.0, 0.01, 0.0])
    c, info = solve_gram(gram, [20, 1, 0], cutoff=0.01, return_info=True)
    np.testing.assert_allclose(c, [1, 0, 0])
    assert info["rank"] == 2
    assert info["effective_dimension"] == 1
    assert info["residual"] == 1
    np.testing.assert_allclose(solve_gram(gram, [20, 1, 0], cutoff=0.009), [1, 100, 0])


def test_batch_and_complex_adjoint():
    gram = np.array([[3, 1j], [-1j, 2]])
    rhs = np.arange(12.0).reshape(2, 3, 2)
    for method, shift in [("direct", 0), ("tikhonov", 0.1)]:
        result = solve_gram(gram, rhs, method=method, alpha=shift or None)
        np.testing.assert_allclose(result @ (gram + shift * np.eye(2)).T, rhs, atol=1e-13)


@pytest.mark.parametrize("kwargs", [
    {"method": "tikhonov"}, {"method": "tikhonov", "alpha": 0},
    {"method": "direct", "cutoff": 1}, {"alpha": 1}, {"cutoff": -1},
])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        solve_gram(np.eye(2), [1, 2], **kwargs)

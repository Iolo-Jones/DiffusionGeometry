"""
Utility functions for basis conversion.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from opt_einsum import contract

from diffusion_geometry._array import asarray, promote_for_signal
from diffusion_geometry.utils.batch_utils import (
    _flatten_batch_dims,
    _restore_batch_dims,
)
from diffusion_geometry.utils.gram import solve_gram

if TYPE_CHECKING:
    from diffusion_geometry.tensors import BaseTensorSpace


def _from_pointwise_basis(
    data: np.ndarray,
    space: "BaseTensorSpace",
    basis_count: int | None = None,
    *,
    method="cutoff",
    cutoff=None,
    alpha=None,
) -> np.ndarray:
    """
    Fit each component of a field in the same scalar basis.

    Parameters
    ----------
    data : ndarray, shape (..., n, components)
        One value per sample point and component, with optional batch axes.
    space : BaseTensorSpace
        Provides the sample weights μ and basis functions φᵢ.
    basis_count : int, optional
        Fit on the first m basis functions. By default use the number
        of coefficient functions in the given space.
    method, cutoff, alpha : optional
        Options for solve_gram. The default cutoff is space.dg.rcond.

    Returns
    -------
    ndarray, shape (..., m * components)
        The coefficients of all components for φ₁, then for φ₂, and so on.
    """
    components = space.component_dim
    if basis_count is None:
        basis_count = space.dim // components

    data = asarray(data, space.dg.function_basis)
    if data.shape[-2:] != (space.dg.n, components):
        raise ValueError(
            f"Data must have trailing shape ({space.dg.n}, {components}), got {data.shape}"
        )

    # Each column of B = Φᵀ diag(μ) data contains the inner products
    # of one component with the m basis functions.
    basis = space.dg.function_basis[:, :basis_count]
    basis = promote_for_signal(basis, data)
    inner_products = basis.T @ (space.dg.measure[:, None] * data)

    functions = space.dg.function_space
    default_fit = method == "cutoff" and cutoff is None and alpha is None
    if default_fit and functions._is_orthonormal:
        coeffs = inner_products
    elif default_fit and basis_count == functions.dim:
        coeffs = promote_for_signal(functions.gram_inv, data) @ inner_products
    else:
        # Restrict the Gram matrix before solving. Fitting just a constant
        # gives the weighted mean, whereas fitting a line and keeping its
        # intercept generally gives a different answer.
        gram = promote_for_signal(functions.gram[:basis_count, :basis_count], data)
        if method == "cutoff" and cutoff is None:
            cutoff = space.dg.rcond
        # solve_gram expects the basis index last.
        coeffs = solve_gram(
            gram, inner_products.swapaxes(-1, -2),
            method=method, cutoff=cutoff, alpha=alpha,
        ).swapaxes(-1, -2)

    return coeffs.reshape(data.shape[:-2] + (basis_count * components,))


def _to_pointwise_basis(
    coeffs: np.ndarray, space: "BaseTensorSpace", basis_count: int | None = None
) -> np.ndarray:
    """
    Change coefficients from function basis to pointwise basis.

    Expects coeffs with trailing shape (basis_count * component_dim).
    Returns data with last dim (dg.n * component_dim).

    Parameters
    ----------
    coeffs : ndarray
        Coefficients with shape (..., basis_count * components).
    space : BaseTensorSpace
        The tensor space.
    basis_count : int, optional
        Number of basis functions used. Defaults to dg.n_coefficients.

    Returns
    -------
    ndarray
        Pointwise data.
    """
    if basis_count is None:
        basis_count = space.dg.n_coefficients
    component_dim = space.component_dim

    coeffs_flat, batch_shape = _flatten_batch_dims(coeffs)
    coeffs_flat_expanded = coeffs_flat.reshape(-1, basis_count, component_dim)

    # Contract: u is (n, basis_count), coeffs is (B, basis_count, c) -> (B, n, c)
    basis = promote_for_signal(space.dg.function_basis[:, :basis_count], coeffs)
    data_flat_expanded = contract("ps,bsc->bpc", basis, coeffs_flat_expanded)

    data_flat = data_flat_expanded.reshape(-1, space.dg.n * component_dim)
    return _restore_batch_dims(data_flat, batch_shape)

"""
Utility functions for basis conversion.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from opt_einsum import contract
from diffusion_geometry.utils.gram import solve_gram
from diffusion_geometry.utils.batch_utils import (
    _flatten_batch_dims,
    _restore_batch_dims,
)


if TYPE_CHECKING:
    from diffusion_geometry.tensors import BaseTensorSpace


def _from_pointwise_basis(
    data: np.ndarray, space: "BaseTensorSpace", basis_count: int | None = None,
    *, method="cutoff", cutoff=None, alpha=None,
) -> np.ndarray:
    """
    Change coefficients from pointwise basis to function basis.

    Expects data with trailing shape (dg.n, component_dim).
    Returns coeffs with last dim (basis_count * component_dim).

    Parameters
    ----------
    data : ndarray
        Pointwise data with shape (..., n, components).
    space : BaseTensorSpace
        The target tensor space.
    basis_count : int, optional
        Number of basis functions to use. Defaults to dg.n_coefficients.
        Use dg.n_function_basis for Functions.

    Returns
    -------
    ndarray
        Coefficients in the function basis.
    """
    components = space.component_dim
    if basis_count is None:
        basis_count = space.dim // components

    data = np.asarray(data)
    if data.ndim < 2 or data.shape[-2:] != (space.dg.n, components):
        raise ValueError(
            f"Data must have trailing shape ({space.dg.n}, {components}), got {data.shape}"
        )

    batch_shape = data.shape[:-2]
    data_flat = data.reshape((-1, space.dg.n, components))  # (batch, n, components)
    coeffs_flat_weak = contract(
        "p,pi,bpI->biI",
        space.dg.measure,
        space.dg.function_basis[:, :basis_count],
        data_flat,
    )  # (batch, basis_count, components)

    functions = space.dg.function_space
    if method == "cutoff" and cutoff is None and alpha is None and (
        basis_count == functions.dim or functions._is_orthonormal
    ):
        # Reuse the cached full-space solve for the default projection.
        coeffs_flat = coeffs_flat_weak
        if not functions._is_orthonormal:
            coeffs_flat = functions.gram_inv @ coeffs_flat_weak
    else:
        # Restrict before solving. A block of the inverse generally gives
        # different coefficients from the inverse of the restricted Gram.
        if method == "cutoff" and cutoff is None:
            cutoff = space.dg.rcond
        coeffs_flat = solve_gram(
            functions.gram[:basis_count, :basis_count],
            coeffs_flat_weak.swapaxes(-1, -2),
            method=method,
            cutoff=cutoff,
            alpha=alpha,
        ).swapaxes(-1, -2)
    coeffs = coeffs_flat.reshape(batch_shape + (basis_count * components,))
    return coeffs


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
    data_flat_expanded = contract(
        "ps,bsc->bpc", space.dg.function_basis[:, :basis_count], coeffs_flat_expanded
    )

    data_flat = data_flat_expanded.reshape(-1, space.dg.n * component_dim)
    return _restore_batch_dims(data_flat, batch_shape)

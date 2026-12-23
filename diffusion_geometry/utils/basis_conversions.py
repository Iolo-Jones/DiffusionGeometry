"""
Utility functions for basis conversion.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from diffusion_geometry._array import asarray, eye, matmul, namespace

if TYPE_CHECKING:
    from diffusion_geometry.tensors import BaseTensorSpace


def _from_pointwise_basis(
    data: np.ndarray, space: "BaseTensorSpace", alpha: float | None = None
) -> np.ndarray:
    """
    Fit each component of a field by a linear combination ∑ᵢ cᵢ φᵢ.

    Least squares with the weights μ gives the normal equations Gc = b, where
    Gᵢⱼ = ⟨φᵢ, φⱼ⟩ and bᵢ = ⟨φᵢ, f⟩. We solve them with the pseudo-inverse of G,
    or solve (G + αI)c = b if a penalty α is given.

    Parameters
    ----------
    data : ndarray, shape (..., n, components)
        One value per sample point and component, with optional batch axes.
    space : BaseTensorSpace
        Provides the sample weights μ and the m basis functions φᵢ.
    alpha : float, optional
        Positive coefficient penalty.

    Returns
    -------
    ndarray, shape (..., m * components)
        The coefficients of all components for φ₁, then for φ₂, and so on.
    """
    dg, components = space.dg, space.component_dim
    data = asarray(data, dg.function_basis)
    if data.shape[-2:] != (dg.n, components):
        raise ValueError(
            f"Data must have trailing shape ({dg.n}, {components}), got {tuple(data.shape)}"
        )

    # Restrict G to the first m functions before solving. Fitting just a constant
    # gives the weighted mean, whereas fitting a line and keeping its intercept
    # generally gives a different answer.
    m, functions = space.dim // components, dg.function_space
    inner_products = matmul(dg.function_basis[:, :m].T, dg.measure[:, None] * data)
    if alpha is None:
        inverse = functions.gram_inv if m == functions.dim else functions.coefficient_gram_inv
    else:
        gram = functions.gram[:m, :m]
        inverse = namespace(gram).linalg.inv(gram + alpha * eye(m, gram))
    return matmul(inverse, inner_products).reshape(data.shape[:-2] + (space.dim,))


def _to_pointwise_basis(coeffs: np.ndarray, space: "BaseTensorSpace") -> np.ndarray:
    """
    Evaluate the components ∑ᵢ cᵢ φᵢ of a field at the sample points.

    Parameters
    ----------
    coeffs : ndarray, shape (..., m * components)
        Coefficients of all components for φ₁, then for φ₂, and so on.
    space : BaseTensorSpace
        Provides the m basis functions φᵢ.

    Returns
    -------
    ndarray, shape (..., n * components)
        The values of all components at the first point, then at the second.
    """
    m, components = space.dim // space.component_dim, space.component_dim
    # One matrix product evaluates the whole batch, with the functions on the last axis.
    coeffs = coeffs.reshape(coeffs.shape[:-1] + (m, components)).swapaxes(-1, -2)
    values = matmul(coeffs.reshape(-1, m), space.dg.function_basis[:, :m].T)
    values = values.reshape(coeffs.shape[:-1] + (space.dg.n,)).swapaxes(-1, -2)
    return values.reshape(coeffs.shape[:-2] + (space.dg.n * components,))

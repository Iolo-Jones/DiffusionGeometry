from typing import Callable, Optional, Tuple

import numpy as np

from diffusion_geometry._array import asarray, indices, is_torch

from .diffusion_process import (
    build_symmetric_kernel_matrix,
    compute_eigenfunction_basis,
)


def integration_weights(n: int, measure, *, like=None) -> np.ndarray:
    """
    Return the n masses μᵢ used in ∫ f dμ = ∑ᵢ μᵢ fᵢ.

    Once any kernel or degree weights have been computed, the remaining
    choices are uniform probability or an explicit array. Preserve the
    scale and zero entries of a supplied measure.
    """
    if n == 0:
        raise ValueError("A measure needs at least one point.")
    if is_torch(like):
        import torch

        if measure is None or (isinstance(measure, str) and measure == "uniform"):
            return like.new_full((n,), 1 / n)
        if isinstance(measure, str):
            raise ValueError("Unknown measure")
        weights = asarray(measure, like)
        if weights.shape != (n,) or not (torch.isfinite(weights) & (weights >= 0)).all():
            raise ValueError("Expected finite nonnegative masses.")
        return weights
    if measure is None or (isinstance(measure, str) and measure == "uniform"):
        return np.full(n, 1.0 / n)
    weights = np.asarray(measure)
    if (
        weights.shape != (n,)
        or weights.dtype.kind not in "iuf"
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
    ):
        raise ValueError("Expected a measure with one finite nonnegative weight per point.")
    return weights.astype(float, copy=True)


class SymmetricKernelConstructor:
    """
    Resolves graph geometric data (kernel, bandwidths, indices) by filling in missing values
    using a symmetric kernel.

    resolve_measure: integration defaults to uniform probability on the sample.
    resolve_function_basis: if {φ_i} is not given, we compute the first n_function_basis
        coefficient functions of the Markov chain.
    resolve_immersion: if immersion_coords is not given, we compute them by regularising data_matrix.
    """

    def __init__(
        self,
        nbr_indices: np.ndarray,
        kernel: np.ndarray,
    ):
        self.nbr_indices = indices(nbr_indices, kernel)
        self.kernel = asarray(kernel)

        # Lazy caches
        self._K_sym: Optional[np.ndarray] = None
        self._row_sums: Optional[np.ndarray] = None

    @property
    def symmetric_kernel_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Lazily computes (K_sym, row_sums).
        """
        if self._K_sym is None:
            self._K_sym, self._row_sums = build_symmetric_kernel_matrix(
                self.kernel, self.nbr_indices
            )
        return self._K_sym, self._row_sums

    @property
    def degrees(self):
        if is_torch(self.kernel):
            from .torch_ops import symmetric_degrees

            if self._row_sums is None:
                self._row_sums = symmetric_degrees(self.nbr_indices, self.kernel)
            return self._row_sums
        return self.symmetric_kernel_data[1]

    def resolve_measure(self, mu=None) -> np.ndarray:
        """
        Choose the measure for integrals over the sample.

        Parameters
        ----------
        mu : {"uniform", "kernel"} or ndarray of shape (n,), optional
            Uniform mass 1/n gives every observation equal weight.
            Kernel mass weights each point by its degree in the symmetrised
            kernel K = (P + Pᵀ)/2. An explicit array gives the masses directly.

        Returns
        -------
        ndarray, shape (n,)
            Integration weights. Changing these leaves the walk P unchanged.
        """
        if isinstance(mu, str) and mu == "kernel":
            degrees = self.degrees
            total = degrees.sum()
            if total <= 0:
                raise ValueError("The kernel measure requires positive total mass.")
            mu = degrees / total
        return integration_weights(self.kernel.shape[0], mu, like=self.kernel)

    def resolve_function_basis(
        self, n_function_basis: int, function_basis: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Resolves the function basis {φ_i}.
        If {φ_i} is not given, we compute the first n_function_basis
        coefficient functions of the Markov chain.
        """
        if function_basis is None:
            # The constant has zero diffusion energy and unit degree norm.
            # A one-column fit needs neither a sparse matrix nor an eigensolve.
            if is_torch(self.kernel) and n_function_basis == 1:
                return self.kernel.new_ones(len(self.kernel), 1)
            K_sym, row_sums = self.symmetric_kernel_data
            function_basis = compute_eigenfunction_basis(
                K_sym, row_sums, n0=int(n_function_basis)
            )
        return asarray(function_basis, self.kernel)

    def resolve_immersion(
        self,
        regularise: Callable,
        data_matrix: Optional[np.ndarray] = None,
        immersion_coords: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Resolves immersion coordinates.
        If missing, computes them by regularising data_matrix.
        """
        if immersion_coords is not None:
            return asarray(immersion_coords, self.kernel)

        if data_matrix is None:
            # We have neither immersion_coords nor data_matrix
            raise ValueError("data_matrix and/or immersion_coords must be provided.")

        # Compute immersion coords by regularising data_matrix
        return regularise(asarray(data_matrix, self.kernel))

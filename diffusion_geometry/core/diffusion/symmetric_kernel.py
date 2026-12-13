from typing import Optional, Tuple, Callable
import numpy as np

from .diffusion_process import (
    build_symmetric_kernel_matrix,
    compute_eigenfunction_basis,
)


def integration_weights(n, measure):
    """Use uniform probability by default and preserve explicit mass and null sets."""
    if n == 0:
        raise ValueError("A measure needs at least one point.")
    if measure is None or (isinstance(measure, str) and measure == "uniform"):
        return np.full(n, 1.0 / n)
    weights = np.asarray(measure)
    if (
        weights.shape != (n,)
        or weights.dtype.kind not in "iuf"
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
    ):
        raise ValueError(
            "Expected measure='uniform', 'legacy', or one finite nonnegative weight per point."
        )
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
        self.nbr_indices = np.asarray(nbr_indices)
        self.kernel = np.asarray(kernel)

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

    def resolve_measure(self, mu=None) -> np.ndarray:
        """Use normalised symmetric kernel degrees only for the legacy policy."""
        if isinstance(mu, str) and mu == "legacy":
            _, row_sums = self.symmetric_kernel_data
            total = row_sums.sum()
            if total <= 0:
                raise ValueError("Legacy kernel measure requires positive total mass.")
            mu = row_sums / total
        return integration_weights(self.kernel.shape[0], mu)

    def resolve_function_basis(
        self, n_function_basis: int, function_basis: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Resolves the function basis {φ_i}.
        If {φ_i} is not given, we compute the first n_function_basis
        coefficient functions of the Markov chain.
        """
        if function_basis is None:
            K_sym, row_sums = self.symmetric_kernel_data
            function_basis = compute_eigenfunction_basis(
                K_sym, row_sums, n0=int(n_function_basis)
            )
        return np.asarray(function_basis)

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
            return np.asarray(immersion_coords)

        if data_matrix is None:
            # We have neither immersion_coords nor data_matrix
            raise ValueError("data_matrix and/or immersion_coords must be provided.")

        # Compute immersion coords by regularising data_matrix
        return regularise(np.asarray(data_matrix))

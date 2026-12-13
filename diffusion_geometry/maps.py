"""Maps between finite samples, acting directly on pointwise values."""

import numpy as np

from diffusion_geometry.core import DiffusionGeometry


def _measure(space):
    weights = np.asarray(space.measure, dtype=float)
    if weights.shape != (space.n,) or not np.all(np.isfinite(weights) & (weights >= 0)):
        raise ValueError("Expected one finite nonnegative weight per point.")
    return weights


def _values(values, n):
    values = np.asarray(values)
    if values.ndim == 0 or values.shape[0] != n:
        raise ValueError(f"Expected {n} points on the first axis.")
    return values


class IndexMap:
    """Map source point i to target point indices[i].

    Values have shape (n_points, ...). All trailing axes are preserved.
    Repeated indices and missed target points are allowed. A point map
    alone makes no assumption about how differential lengths change.
    """

    def __init__(
        self, source: DiffusionGeometry, target: DiffusionGeometry, indices
    ) -> None:
        array = np.asarray(indices)
        if array.shape != (source.n,):
            raise ValueError("Expected one target index per source point.")
        # NumPy silently converts a mixed list of booleans and integers to integers.
        if array.dtype.kind not in "iu" or (
            not isinstance(indices, np.ndarray)
            and any(isinstance(i, (bool, np.bool_)) for i in indices)
        ):
            raise TypeError("Indices must be integers, excluding booleans.")
        if np.any(array < 0) or np.any(array >= target.n):
            raise ValueError("Target index out of bounds.")

        self.source = source
        self.target = target
        self.indices = array.astype(np.intp, copy=True)
        self.indices.flags.writeable = False

    def pullback(self, values) -> np.ndarray:
        """Read target values at the image of each source point."""
        return _values(values, self.target.n)[self.indices]

    def pushforward_measure(self) -> np.ndarray:
        """Sum the source weights mapping to each target point."""
        return np.bincount(
            self.indices, weights=_measure(self.source), minlength=self.target.n
        )

    def compression_bound(self) -> float:
        """Least K for which the pushed mass is at most K times the target mass."""
        mass = self.pushforward_measure()
        weights = _measure(self.target)
        if np.any((weights == 0) & (mass > 0)):
            return np.inf
        positive = weights > 0
        return float(np.max(mass[positive] / weights[positive], initial=0))

    def _normalised_fibre_sum(self, values, denominator):
        values = _values(values, self.source.n)
        axes = (1,) * (values.ndim - 1)
        weighted = values * _measure(self.source).reshape((-1,) + axes)
        sums = np.zeros((self.target.n,) + values.shape[1:], dtype=weighted.dtype)
        np.add.at(sums, self.indices, weighted)
        divisor = denominator.reshape((-1,) + axes)
        # A zero divisor occurs only on a fibre of zero mass.
        return np.divide(sums, divisor, out=sums, where=divisor > 0)

    def adjoint(self, values) -> np.ndarray:
        """Apply the weighted adjoint of pullback to source values.

        Divide each fibre's weighted sum by the target point's weight.
        Positive mass sent to a zero-weight point precludes an L² adjoint.
        Return zero at all other zero-weight points.
        """
        weights = _measure(self.target)
        null = weights == 0
        if np.any(null) and np.any(self.pushforward_measure()[null] > 0):
            raise ValueError("Positive source mass maps to a zero-weight target point.")
        return self._normalised_fibre_sum(values, weights)

    def fibre_average(self, values) -> np.ndarray:
        """Average source values within each fibre, returning zero for zero mass."""
        return self._normalised_fibre_sum(values, self.pushforward_measure())

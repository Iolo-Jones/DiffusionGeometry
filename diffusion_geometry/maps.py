"""Maps between finite samples, acting directly on pointwise values."""

import numpy as np
from scipy import sparse

from diffusion_geometry.core import DiffusionGeometry
from diffusion_geometry.core.diffusion.sparse_walk import SparseWalk
from diffusion_geometry.operators import LinearOperator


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


def _trial_basis(gram, load):
    """Whiten the numerical range of gram, or return None if load sees its kernel.

    Only roundoff counts as null here. A deliberate cutoff in a subsequent
    fit can omit small directions that still contribute to a norm bound.
    """
    values, vectors = np.linalg.eigh(gram)
    tol = len(values) * np.finfo(values.dtype).eps
    threshold = tol * np.max(np.abs(values), initial=0)
    if np.any(values < -threshold):
        raise ValueError("Expected a positive semidefinite Gram matrix.")
    keep = values > threshold
    if not keep.all():
        defect = np.linalg.norm(load @ vectors[:, ~keep])
        if defect > 32 * tol * np.linalg.norm(load):
            return None
    return vectors[:, keep] / np.sqrt(values[keep])


def _squared_norm(gram, image_gram):
    """Largest ratio of image and input squared lengths on the trials."""
    basis = _trial_basis(gram, image_gram)
    if basis is None:
        return np.inf
    reduced = basis.conj().T @ image_gram @ basis
    return float(np.max(np.linalg.eigvalsh(reduced), initial=0))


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

    def pullback_operator(self, degree=0) -> LinearOperator:
        """Pull target functions back and project onto the source trials.

        The operator's adjoint transports source functions back to the target.
        Projection at an intermediate space can change a composition. Use
        pullback on values to compose maps before projecting.
        """
        if degree != 0:
            raise ValueError("Only scalar functions (degree 0) are supported.")
        x, y = self.source, self.target
        samples = self.pullback(y.function_basis)
        load = x.function_basis.conj().T @ (_measure(x)[:, None] * samples)
        if _trial_basis(y.function_space.gram, load) is None:
            raise ValueError("Projected pullback depends on a Gram-null direction.")
        return LinearOperator(y.function_space, x.function_space, weak_matrix=load)

    def trial_compression_bound(self) -> float:
        """Squared pullback norm on the target function trials, before projection.

        A target trial with zero norm but a nonzero pullback gives infinity,
        even if projection onto the source trials would discard that pullback.
        """
        samples = self.pullback(self.target.function_basis)
        image = samples.conj().T @ (_measure(self.source)[:, None] * samples)
        return _squared_norm(self.target.function_space.gram, image)

    def edge_stretch_bound(self, source_walk: SparseWalk, target_walk: SparseWalk) -> float:
        """Least c with Gamma_X(f ∘ F) <= c² Gamma_Y(f) ∘ F for the given walks.

        Uses uncentred pairings on all vertex functions. Collapsed edges
        contribute nothing. A source edge mapping to a missing edge gives
        infinity. Unlike compression, this test uses no integration weights.
        """
        source = source_walk.edge_rates().tocoo()
        target = target_walk.edge_rates()
        if source.shape[0] != self.source.n or target.shape[0] != self.target.n:
            raise ValueError("Walk sizes must match the source and target sizes.")

        # Coalesce neighbours with the same image, separately at each source point.
        rates = sparse.csr_matrix(
            (source.data, (source.row, self.indices[source.col])),
            shape=(self.source.n, self.target.n),
        ).tocoo()
        starts = self.indices[rates.row]
        keep = starts != rates.col
        if not keep.any():
            return 0.0
        reference = np.asarray(target[starts[keep], rates.col[keep]]).ravel()
        if np.any(reference == 0):
            return np.inf
        return float(np.sqrt(np.max(rates.data[keep] / reference)))

"""How functions and their integrals change under a map of samples."""

import numpy as np
from scipy import sparse

from .core import DiffusionGeometry
from .core.diffusion.sparse_walk import SparseWalk
from .operators import LinearOperator
from .utils.indices import validate_indices


def _point_values(values, n):
    values = np.asarray(values)
    if values.shape[:1] != (n,):
        raise ValueError(f"Expected {n} points on the first axis.")
    return values


def _measure(space):
    weights = np.asarray(space.measure, dtype=float)
    if weights.shape != (space.n,) or not np.all(np.isfinite(weights) & (weights >= 0)):
        raise ValueError("Expected one finite nonnegative weight per point.")
    return weights


class IndexMap:
    """
    A map F : X → Y specified by one target index per source point.

    Suppose two instruments record the temperature at three sites. If the
    first two sites share an instrument, indices = [0, 0, 1]. Readings
    [4, 7] on Y give temperatures [4, 4, 7] on X by composition with F.

    Parameters
    ----------
    source : DiffusionGeometry
        X, the sample of sites where we want a value.
    target : DiffusionGeometry
        Y, the sample of instruments where we have measured values.
    indices : integer array, shape (source.n,)
        indices[i] = F(i), between 0 and target.n − 1. Several points
        can have the same image and some target points can be missed.
    """

    def __init__(self, source: DiffusionGeometry, target: DiffusionGeometry, indices):
        self.source = source
        self.target = target
        self.indices = validate_indices(indices, source.n, target.n)

    def pullback_values(self, values) -> np.ndarray:
        """
        Evaluate the function F* f = f ∘ F at every point of X.

        Parameters
        ----------
        values : array, shape (target.n, ...)
            Samples of f on Y, with one column per signal for a matrix.

        Returns
        -------
        ndarray, shape (source.n, ...)
            Row i is values[indices[i]]. No fitting is involved.
            For a map between coefficient spaces use function_pullback().
        """
        return _point_values(values, self.target.n)[self.indices]

    def pushforward_measure(self) -> np.ndarray:
        """Return the mass ν(y) = ∑_{F(x)=y} μ_X(x) at each of the target.n points."""
        return np.bincount(
            self.indices, weights=_measure(self.source), minlength=self.target.n
        )

    def compression_bound(self) -> float:
        """
        How much mass can F concentrate at one point?

        Return the least K such that F_*μ_X ≤ K μ_Y. This is the squared
        norm of pullback on all functions. Sending positive mass to a
        point of zero target weight gives infinity.
        """
        mass = self.pushforward_measure()
        weights = _measure(self.target)
        if np.any((weights == 0) & (mass > 0)):
            return np.inf
        positive = weights > 0
        return float(np.max(mass[positive] / weights[positive], initial=0))

    def _normalised_fibre_sum(self, values, denominator):
        """Sum μ_X(x) g(x) over each fibre, then divide by its chosen mass."""
        values = _point_values(values, self.source.n)
        axes = (1,) * (values.ndim - 1)
        weighted = values * _measure(self.source).reshape((-1,) + axes)
        sums = np.zeros((self.target.n,) + values.shape[1:], dtype=weighted.dtype)
        np.add.at(sums, self.indices, weighted)
        divisor = denominator.reshape((-1,) + axes)
        return np.divide(sums, divisor, out=sums, where=divisor > 0)

    def pushforward_values(self, values) -> np.ndarray:
        """
        Apply the adjoint of function pullback, ⟨F* f, g⟩_X = ⟨f, F_* g⟩_Y.

        For values g of shape (source.n, ...), return the target array
        F_* g(y) = ∑_{F(x)=y} μ_X(x) g(x) / μ_Y(y).
        At a zero-weight target point we return zero if its preimage
        has zero mass too. Otherwise no adjoint on L² classes exists.
        """
        weights = _measure(self.target)
        if np.any((weights == 0) & (self.pushforward_measure() > 0)):
            raise ValueError("Positive source mass maps to a zero-weight target point.")
        return self._normalised_fibre_sum(values, weights)

    def fibre_average(self, values) -> np.ndarray:
        """
        Average source values g over the points mapping to each y in Y.

        Input shape (source.n, ...) becomes (target.n, ...). Divide the
        weighted sum by F_*μ_X(y), the mass that arrived at y. Thus a
        constant stays constant wherever mass arrived. Return zero elsewhere.
        """
        return self._normalised_fibre_sum(values, self.pushforward_measure())

    def function_pullback(self) -> LinearOperator:
        """
        Project f ∘ F onto the source function basis.

        Returns
        -------
        LinearOperator
            Y.function_space → X.function_space. For target basis ψ and
            source basis φ, column j records ⟨φᵢ, ψⱼ ∘ F⟩_X. Solving with
            the source Gram matrix gives the fitted coefficients.

        Projection can lose information. To compose maps on samples
        without projecting at each intermediate step, use pullback_values.
        """
        source, target = self.source, self.target
        measured_basis = self.pullback_values(target.function_basis)
        load = source.function_basis.conj().T @ (_measure(source)[:, None] * measured_basis)
        return _projected_pullback(source.function_space, target.function_space, load)

    def trial_compression_bound(self) -> float:
        """Return max ‖f ∘ F‖²_X / ‖f‖²_Y over the target function span.

        Measure the numerator before projection. If a function of zero
        target norm has a nonzero image, this bound is infinite even when
        the source projection discards the entire image.
        """
        samples = self.pullback_values(self.target.function_basis)
        image_gram = samples.conj().T @ (_measure(self.source)[:, None] * samples)
        return _squared_norm(self.target.function_space.gram, image_gram)

    def edge_stretch_bound(self, source_walk: SparseWalk, target_walk: SparseWalk) -> float:
        """
        Find the least c with Γ_X(f ∘ F) ≤ c² Γ_Y(f) ∘ F for all functions f.

        Supply the walks on X and Y in the same vertex order as the two
        samples. Each uses increments about the starting vertex. A collapsed
        edge costs nothing. A step whose image is impossible on Y gives
        infinite stretch. The integration weights play no role here.
        """
        source = source_walk.edge_rates().tocoo()
        target = target_walk.edge_rates()
        if source.shape[0] != self.source.n or target.shape[0] != self.target.n:
            raise ValueError("Walk sizes must match the source and target sizes.")

        # At x add the rates of all steps arriving at the same target y.
        # A single indicator function at y attains the corresponding ratio.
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


def _projected_pullback(source_space, target_space, load):
    """A zero target field must give zero pairings with every source test."""
    if _trial_basis(target_space.gram, load) is None:
        raise ValueError("Projected pullback depends on a Gram-null direction.")
    return LinearOperator(target_space, source_space, weak_matrix=load)


def _trial_basis(gram, load):
    """Find Gram-orthonormal trials, or return None if Gv = 0 but load @ v ≠ 0.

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

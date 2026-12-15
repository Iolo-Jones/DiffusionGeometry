"""Functions, covariant tensors and velocities under a map of samples."""

from functools import cached_property

import numpy as np
from opt_einsum import contract
from scipy import sparse

from diffusion_geometry._array import asarray, is_torch, namespace
from diffusion_geometry._array import indices as device_indices

from .core import DiffusionGeometry
from .core.diffusion.carre_du_champ import gamma_02, gamma_02_sym, gamma_compound
from .core.diffusion.sparse_walk import SparseWalk
from .operators import LinearOperator
from .utils.indices import validate_indices


def _point_values(values, n):
    values = asarray(values)
    if values.shape[:1] != (n,):
        raise ValueError(f"Expected {n} points on the first axis.")
    return values


def _measure(space):
    if is_torch(space.measure):
        return space.measure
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
        if is_torch(source.measure):
            ids = device_indices(indices, source.measure)
            if ids.shape != (source.n,) or ((ids < 0) | (ids >= target.n)).any():
                raise ValueError("Expected one valid target index per source point.")
            self.indices = ids.clone()
        else:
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
        values = asarray(values, self.target.measure)
        return _point_values(values, self.target.n)[self.indices]

    def pushforward_measure(self) -> np.ndarray:
        """Return the mass ν(y) = ∑_{F(x)=y} μ_X(x) at each of the target.n points."""
        if is_torch(self.indices):
            weights = self.source.measure
            return weights.new_zeros(self.target.n).index_add(0, self.indices, weights)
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
        if ((weights == 0) & (mass > 0)).any():
            return np.inf
        positive = weights > 0
        ratios = mass[positive] / weights[positive]
        return ratios.max() if len(ratios) else 0.

    def _normalised_fibre_sum(self, values, denominator):
        """Sum μ_X(x) g(x) over each fibre, then divide by its chosen mass."""
        values = _point_values(asarray(values, self.source.measure), self.source.n)
        axes = (1,) * (values.ndim - 1)
        weighted = values * _measure(self.source).reshape((-1,) + axes)
        if is_torch(weighted):
            sums = weighted.new_zeros((self.target.n,) + values.shape[1:])
            sums.index_add_(0, self.indices, weighted)
            return sums / denominator.masked_fill(denominator == 0, 1).reshape((-1,) + axes)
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
        if ((weights == 0) & (self.pushforward_measure() > 0)).any():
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

    @cached_property
    def _coordinate_pairings(self):
        """Γ_X(xᵢ, yⱼ ∘ F) pairs dxᵢ with F*dyⱼ at every source point."""
        return self.source.triple.cdc(
            self.source.immersion_coords, self.pullback_values(self.target.immersion_coords)
        )

    def form_pullback(self, degree=1) -> LinearOperator:
        """
        Pull a k-form on Y back to the k-form trials on X.

        For example, F*(f du ∧ dv) = (f ∘ F) d(u ∘ F) ∧ d(v ∘ F).
        Pair this expression with each source basis form before projecting.
        The determinant supplies the sign when two coordinates swap.

        Parameters
        ----------
        degree : int
            Number k of differential factors, at most the dimension of
            either coordinate frame. Degree zero gives function_pullback().

        Returns
        -------
        LinearOperator
            Y.form_space(k) → X.form_space(k).
        """
        if not isinstance(degree, (int, np.integer)) or isinstance(degree, bool):
            raise TypeError("Form degree must be an integer.")
        if not 0 <= degree <= min(self.source.dim, self.target.dim):
            raise ValueError("Form degree must fit both coordinate frames.")
        if degree == 0:
            return self.function_pullback()
        _, minors = gamma_compound(self._coordinate_pairings, degree)
        return self._covariant_pullback(
            self.source.form_space(degree), self.target.form_space(degree), minors
        )

    def tensor_pullback(self, *, symmetric=False) -> LinearOperator:
        """
        Pull a covariant two-tensor on Y back to the tensor trials on X.

        F*(du ⊗ dv) = d(u ∘ F) ⊗ d(v ∘ F). Each slot contributes one
        coordinate pairing. No inverse of F is needed.

        Parameters
        ----------
        symmetric : bool
            Use upper triangular coefficients for a symmetric tensor.

        Returns
        -------
        LinearOperator
            From Y.tensor02_space to X.tensor02_space, or between the
            corresponding tensor02sym_space objects if symmetric.
        """
        if symmetric:
            return self._covariant_pullback(
                self.source.tensor02sym_space, self.target.tensor02sym_space,
                gamma_02_sym(self._coordinate_pairings),
            )
        return self._covariant_pullback(
            self.source.tensor02_space, self.target.tensor02_space,
            gamma_02(self._coordinate_pairings),
        )

    def _covariant_pullback(self, source_space, target_space, pairings):
        """Integrate ⟨φᵢ dx_I, (ψⱼ ∘ F) F*dy_J⟩ against the source measure."""
        load = _integrated_pairings(
            _coefficient_basis(self.source),
            self.pullback_values(_coefficient_basis(self.target)),
            pairings,
            _measure(self.source),
        )
        return _projected_pullback(source_space, target_space, load)

    @cached_property
    def along(self):
        """Target covectors along the map with coefficients on the source."""
        return AlongMap(self)

    def differential(self, field):
        """Projected velocities along the map, shape (..., source.n, target.dim).

        The entries are the velocity applied to the target immersion
        coordinates. Multiple preimages retain their individual velocities.
        """
        self._check_field(field)
        x, y = self.source, self.target
        coeffs = field.coeffs @ self.along.differential_matrix.T
        blocks = coeffs.reshape(coeffs.shape[:-1] + (x.n_coefficients, y.dim))
        return contract("pi,...il,prl->...pr", _coefficient_basis(x), blocks,
                         self.along.target_metric)

    def pushforward_field(self, field):
        """Fit a single vector field on Y from a vector field on X.

        For each target one-form ω, the result pairs with ω as the
        source field pairs with F*ω. This combines velocities over each
        fibre. Use differential(field) to keep them separate.
        """
        self._check_field(field)
        return self.form_pullback(1).adjoint(field.flat()).sharp()

    def _check_field(self, field):
        if getattr(field, "space", None) != self.source.vector_field_space:
            raise ValueError("Expected a vector field on the source.")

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
        source = source_walk.edge_rates()
        target = target_walk.edge_rates()
        if source.shape[0] != self.source.n or target.shape[0] != self.target.n:
            raise ValueError("Walk sizes must match the source and target sizes.")

        # At x add the rates of all steps arriving at the same target y.
        # A single indicator function at y attains the corresponding ratio.
        if is_torch(source):
            from .core.diffusion.torch_sparse import coo

            i, j = source.indices()
            n = self.target.n
            rates = coo(i, self.indices[j], source.values(), (self.source.n, n))
            i, j = rates.indices()
            keep = self.indices[i] != j
            if not keep.any():
                return 0.
            keys = target.indices()[0] * n + target.indices()[1]
            query = (self.indices[i] * n + j)[keep]
            where = namespace(keys).searchsorted(keys, query)
            if (where == len(keys)).any() or (keys[where] != query).any():
                return np.inf
            return (rates.values()[keep] / target.values()[where]).max().sqrt()
        source = source.tocoo()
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
    xp = namespace(gram)
    values, vectors = xp.linalg.eigh(gram)
    tol = len(values) * xp.finfo(values.dtype).eps
    threshold = tol * abs(values).max() if len(values) else 0
    if (values < -threshold).any():
        raise ValueError("Expected a positive semidefinite Gram matrix.")
    keep = values > threshold
    if not keep.all():
        defect = xp.linalg.norm(load @ vectors[:, ~keep])
        if defect > 32 * tol * xp.linalg.norm(load):
            return None
    return vectors[:, keep] / xp.sqrt(values[keep])


def _squared_norm(gram, image_gram):
    """Largest ratio of image and input squared lengths on the trials."""
    basis = _trial_basis(gram, image_gram)
    if basis is None:
        return np.inf
    reduced = basis.conj().T @ image_gram @ basis
    if not len(reduced):
        return 0.
    largest = namespace(reduced).linalg.eigvalsh(reduced).max()
    return largest.clamp_min(0) if is_torch(largest) else max(0., largest)


def _coefficient_basis(space):
    """Scalar functions multiplying each coordinate tensor."""
    return space.function_basis[:, :space.n_coefficients]


def _integrated_pairings(left, right, metric, weights):
    """Integrate each coordinate pairing against two basis functions.

    Flatten (function, coordinate) together on each side, matching the
    coefficient order of FormSpace and Tensor02Space.
    """
    load = contract(
        "p,pi,pj,prl->irjl", weights, left.conj(), right, metric
    )
    return load.reshape(left.shape[1] * metric.shape[1], right.shape[1] * metric.shape[2])


class AlongMap:
    """Compare lengths along the map with lengths after pulling back.

    For a segment included in a square, dy can have positive length at
    every image point but vanish on the segment. The two Gram matrices
    integrate Γ_Y(yᵢ, yⱼ) ∘ F and Γ_X(yᵢ ∘ F, yⱼ ∘ F), respectively.

    Bounds concern the selected coordinate frames and trial functions.
    They certify the full fibres only if the coordinates generate them and
    the trials resolve all points.
    """

    def __init__(self, mapping):
        self.mapping = mapping
        self.target_metric = mapping.pullback_values(mapping.target.cache.gamma_coords)
        z = mapping.pullback_values(mapping.target.immersion_coords)
        self.pulled_metric = mapping.source.triple.cdc(z, z)

    def frame_ranks(self):
        """Pointwise ranks of the target frame and of its pullback."""
        return (namespace(self.gram).linalg.matrix_rank(self.target_metric),
                namespace(self.gram).linalg.matrix_rank(self.pulled_metric))

    def _integrated_metric(self, metric):
        x = self.mapping.source
        return _integrated_pairings(_coefficient_basis(x), _coefficient_basis(x), metric, _measure(x))

    @cached_property
    def gram(self):
        """Ambient covectors at the image, integrated on the source."""
        return self._integrated_metric(self.target_metric)

    @cached_property
    def pullback_gram(self):
        """Lengths of those same presentations as source covectors."""
        return self._integrated_metric(self.pulled_metric)

    def stretch_bound(self):
        """Greatest trial length ratio, infinite if a null direction gains length."""
        return _squared_norm(self.gram, self.pullback_gram) ** .5

    @cached_property
    def differential_matrix(self):
        """Project the adjoint of pullback into the trials along the map."""
        basis = _trial_basis(self.gram, self.pullback_gram)
        if basis is None:
            raise ValueError("Pullback along the map depends on a Gram-null direction.")
        load = self._integrated_metric(self.mapping._coordinate_pairings.swapaxes(1, 2).conj())
        return basis @ (basis.conj().T @ load)

    def immersion_bound(self):
        """Least stretch of the projected differential on non-null source trials."""
        gram = self.mapping.source.form_space(1).gram
        action = self.differential_matrix
        image = action.conj().T @ self.gram @ action
        basis = _trial_basis(gram, image)
        if basis is None:
            raise ValueError("Differential depends on a Gram-null source direction.")
        if not basis.shape[1]:
            return np.inf
        values = namespace(gram).linalg.eigvalsh(basis.conj().T @ image @ basis)
        return values[0].clamp_min(0).sqrt() if is_torch(values) else np.sqrt(max(0., values[0]))

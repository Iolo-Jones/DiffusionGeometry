"""Local diffusion geometry from the transition probabilities of a graph.

The same code runs on SciPy sparse matrices and on torch tensors, following
the type of the matrix passed in.
"""

from diffusion_geometry._array import (
    arange,
    asarray,
    index_sum,
    indices,
    is_complex,
    is_torch,
    namespace,
    ones,
    repeat,
    sparse_entries,
    sparse_matrix,
)

from .carre_du_champ import step_pairing


class SparseWalk:
    """
    A random walk on n vertices. Row i tells us where a step from i can end.

    On the path 0—1—2, take f(i) = i. A step from the middle changes f
    by ±1 with equal probability. The mean change vanishes, but the mean
    squared change is one, so Γ(f, f) = 1/2 there.

    Parameters
    ----------
    matrix : scipy.sparse matrix or torch tensor, shape (n, n)
        Transition probabilities P[i, j] from i to j, or edge weights if
        adjacency=True. Entries must be finite and nonnegative.
    adjacency : bool, default False
        Normalise edge weights by the row sums. A vertex with no outgoing
        edges then stays where it is. Otherwise rows must already sum to one.
    bandwidths : array, shape (n,), optional
        Positive time scales ρᵢ for the generator Lf = (Pf − f) / ρ.
        Each defaults to one.

    Examples
    --------
    >>> path = sparse.diags([1., 1.], [-1, 1], shape=(3, 3))
    >>> walk = SparseWalk(path, adjacency=True)
    >>> walk.generator([0, 1, 2], rows=[1])
    array([0.])
    >>> walk.gamma([0, 1, 2], [0, 1, 2], rows=[1])
    array([0.5])
    """

    def __init__(self, matrix, *, adjacency=False, bandwidths=None):
        if getattr(matrix, "ndim", None) != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("Expected a square sparse matrix")
        n = matrix.shape[0]
        i, j, w = sparse_entries(matrix)
        xp = namespace(w)
        if is_complex(w) or not (xp.isfinite(w) & (w >= 0)).all():
            raise ValueError("Weights must be real, finite and nonnegative")
        i, j, w = i[w > 0], j[w > 0], w[w > 0]

        row_sums = index_sum(w, i, n)
        if not xp.isfinite(row_sums).all():
            raise ValueError("Row sums must be finite")
        rounding = max(1e-6, xp.finfo(w.dtype).eps ** 0.5)
        if not adjacency and not (abs(row_sums - 1) <= rounding).all():
            raise ValueError("Transition rows must sum to one")

        # Keep the steps as lists sorted by starting vertex, with the first
        # step out of vertex i at position row_starts[i]. A vertex with no
        # steps out stays where it is: every increment from it is zero.
        self._i, self._j = i, j
        self._p = w / row_sums[i]
        self._row_starts = xp.searchsorted(i, arange(n + 1, like=i))

        rho = ones(n, like=w) if bandwidths is None else 1.0 * asarray(bandwidths, w)
        if rho.shape != (n,) or not (xp.isfinite(rho) & (rho > 0)).all():
            raise ValueError("Expected a finite positive bandwidth per vertex")
        self._rho = rho

    def _check(self, rows):
        """The given vertices as an array of indices, by default all of them."""
        n = len(self._rho)
        if rows is None:
            return arange(n, like=self._i)
        try:
            rows = indices(rows, self._i)
        except TypeError as error:
            raise ValueError("Expected a sequence of integer vertex indices") from error
        if rows.ndim != 1 or ((rows < 0) | (rows >= n)).any():
            raise ValueError("Expected a one-dimensional sequence of vertex indices")
        return rows

    def _ranges(self, rows):
        """Position of the first step out of each vertex, and number of steps."""
        starts = self._row_starts[rows]
        return starts, self._row_starts[rows + 1] - starts

    def _select(self, rows):
        """
        The steps out of the given vertices, in order and with repetitions.

        Returns (rows, out, j, p): step e goes from rows[out[e]] to j[e]
        with probability p[e], and out is sorted.
        """
        if rows is None:
            return self._check(None), self._i, self._j, self._p
        rows = self._check(rows)
        starts, counts = self._ranges(rows)
        out = repeat(arange(len(rows), like=rows), counts)
        offsets = arange(len(out), like=rows) - repeat(counts.cumsum(0) - counts, counts)
        positions = starts[out] + offsets
        return rows, out, self._j[positions], self._p[positions]

    def _values(self, f):
        """One value per vertex. Integers become floats so that differences can be negative."""
        f = asarray(f, self._rho)  # torch values take the dtype of rho
        if not is_torch(f) and f.dtype.kind in "biu":
            f = f.astype(float)
        if f.shape[:1] != self._rho.shape:
            raise ValueError("Expected one value per vertex")
        return f

    def edge_rates(self):
        """
        Return the coefficients aᵢⱼ = P[i, j] / (2ρᵢ) of the uncentred Γ.

        The result is a new (n, n) sparse matrix. We omit the diagonal because
        staying at i makes every increment f(j) − f(i) zero.
        """
        moves = self._i != self._j
        i, j = self._i[moves], self._j[moves]
        n = len(self._rho)
        return sparse_matrix(i, j, self._p[moves] / (2 * self._rho[i]), (n, n))

    def generator(self, f, *, rows=None):
        """
        Apply the generator, the mean change per unit time:

            Lf(i) = (Pf(i) − f(i)) / ρᵢ.

        Supply one scalar f[i] per vertex. Returns one value per starting
        vertex in rows, in the order given, or all n values by default.
        """
        f = self._values(f)
        if f.ndim != 1:
            raise ValueError("Expected one scalar per vertex")
        rows, out, j, p = self._select(rows)
        return index_sum(p * (f[j] - f[rows[out]]), out, len(rows)) / self._rho[rows]

    def gamma(self, f, h, *, rows=None, use_mean_centres=False):
        """
        Carré du champ of f and h at each starting vertex i,

        Γᵢ(f, h) = Σⱼ P[i, j] (f(j) − f(i)) (h(j) − h(i)) / (2ρᵢ).

        Parameters
        ----------
        f, h : arrays, shapes (n, *F) and (n, *H)
            Measurements at every vertex. Trailing axes index components.
        rows : sequence of int, optional
            Evaluate only these starting vertices, in order. Defaults to all.
        use_mean_centres : bool, default False
            Replace f(i), h(i) by Pf(i), Ph(i) to measure covariance between
            destinations. A deterministic step then has zero energy even
            when it changes f.

        Returns
        -------
        array, shape (len(rows), *F, *H)
            One pairing per component of f and h at each requested vertex.
        """
        f, h = self._values(f), self._values(h)
        rows = self._check(rows)
        return step_pairing(
            f, h, rows, *self._ranges(rows), self._j, self._p, self._rho[rows], use_mean_centres
        )

    def gamma2(self, f, h=None, *, rows=None):
        """
        Iterated carré du champ Γ₂ of f and h at each starting vertex,

        2Γ₂(f, h) = LΓ(f, h) − Γ(Lf, h) − Γ(f, Lh).

        Supply scalar functions of shape (n,). Omitting h gives Γ₂(f, f).
        Returns one scalar per vertex in rows, or all n values by default.
        Here Γ always uses increments from the starting vertex.
        """
        f = self._values(f)
        h = f if h is None else self._values(h)
        if f.ndim != 1 or h.ndim != 1:
            raise ValueError("Expected one scalar per vertex")
        all_rows = rows is None
        rows, out, j, p = self._select(rows)

        # The outer step needs Lf, Lh and Γ at both ends of every step.
        if all_rows:
            vertices, start, end = None, out, j
        else:
            # Evaluate them only on the vertices involved, and reindex.
            xp = namespace(j)
            vertices, inverse = xp.unique(xp.concatenate((rows, j)), return_inverse=True)
            start, end = inverse[: len(rows)][out], inverse[len(rows):]
        Lf = self.generator(f, rows=vertices)
        Lh = Lf if h is f else self.generator(h, rows=vertices)
        gamma = self.gamma(f, h, rows=vertices)

        # Sum each term of 2Γ₂ over the steps i → j:
        #   LΓ:       P[i, j] (Γ(j) − Γ(i)) / ρᵢ
        #   Γ(Lf, h): P[i, j] (Lf(j) − Lf(i)) (h(j) − h(i)) / (2ρᵢ), and Γ(f, Lh).
        rho = self._rho[rows[out]]
        df, dh = f[j] - f[rows[out]], h[j] - h[rows[out]]
        change = (gamma[end] - gamma[start]) / rho
        cross = ((Lf[end] - Lf[start]) * dh + df * (Lh[end] - Lh[start])) / (2 * rho)
        return index_sum(p * (change - cross), out, len(rows)) / 2

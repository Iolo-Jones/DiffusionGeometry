"""Local diffusion geometry from the transition probabilities of a graph."""

import numpy as np
from scipy import sparse

from diffusion_geometry._array import asarray, is_torch

from .carre_du_champ import _graph_pairing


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
        if is_torch(matrix):
            from .torch_sparse import Transition

            self._transition = Transition(matrix, adjacency, bandwidths)
            self._rho = self._transition.rho
            return
        if (not sparse.issparse(matrix) or matrix.ndim != 2
                or matrix.shape[0] != matrix.shape[1]):
            raise ValueError("Expected a square sparse matrix")
        n = matrix.shape[0]
        weights = matrix.tocoo()
        if (np.iscomplexobj(weights.data) or not np.isfinite(weights.data).all()
                or np.any(weights.data < 0)):
            raise ValueError("Weights must be real, finite and nonnegative")

        # Convert to float before combining parallel edges to avoid integer overflow.
        transition = sparse.csr_matrix(weights.astype(float), copy=True)
        transition.sum_duplicates()
        transition.eliminate_zeros()
        row_sums = np.asarray(transition.sum(axis=1)).ravel()
        if not np.isfinite(row_sums).all():
            raise ValueError("Row sums must be finite")
        if not adjacency and not np.allclose(row_sums, 1, rtol=1e-6, atol=0):
            raise ValueError("Transition rows must sum to one")

        # CSR stores each row contiguously. Empty rows have no entries to divide.
        row_lengths = np.diff(transition.indptr)
        transition.data /= np.repeat(row_sums, row_lengths)
        isolated = row_sums == 0
        if isolated.any():
            transition += sparse.diags(isolated.astype(float))

        rho = np.ones(n) if bandwidths is None else np.array(bandwidths, dtype=float)
        if rho.shape != (n,) or not np.isfinite(rho).all() or np.any(rho <= 0):
            raise ValueError("Expected a finite positive bandwidth per vertex")
        self._transition = transition
        self._rho = rho

    def _rows(self, rows):
        """Select starting vertices, preserving order and repetitions."""
        n = self._transition.shape[0]
        if rows is None:
            return np.arange(n)
        rows = np.asarray(rows)
        if rows.ndim != 1 or (rows.size and rows.dtype.kind not in "iu"):
            raise ValueError("Expected a one-dimensional sequence of vertex indices")
        if np.any(rows < 0) or np.any(rows >= n):
            raise ValueError("Vertex index out of range")
        return rows.astype(np.intp, copy=False)

    def edge_rates(self):
        """
        Return the coefficients aᵢⱼ = P[i, j] / (2ρᵢ) of the uncentred Γ.

        The result is a new (n, n) CSR matrix. We omit the diagonal because
        staying at i makes every increment f(j) − f(i) zero.
        """
        if is_torch(self._rho):
            return self._transition.rates()
        rates = self._transition.copy()
        rates.data /= np.repeat(2 * self._rho, np.diff(rates.indptr))
        rates.setdiag(0)
        rates.eliminate_zeros()
        return rates

    def generator(self, f, *, rows=None):
        """
        Compute the mean change per unit time, Lf(i) = (Pf(i) − f(i)) / ρᵢ.

        Supply one scalar f[i] per vertex. Returns one value per starting
        vertex in rows, in the order given, or all n values by default.
        """
        values = asarray(f, self._rho)
        if values.shape != self._rho.shape:
            raise ValueError("Expected one scalar per vertex")
        if is_torch(self._rho):
            return self._transition.generator(values, rows)
        rows = self._rows(rows)
        return (self._transition[rows] @ values - values[rows]) / self._rho[rows]

    def gamma(self, f, h, *, rows=None, use_mean_centres=False, block_bytes=1024**2):
        """
        Pair changes in two measurements over one step from vertex i.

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
        block_bytes : int or None, optional
            Above this many bytes of edge outer products (default 1 MiB),
            NumPy splits the reduction into blocks and torch uses grouped
            matrix products. None materialises all edge products at once.

        Returns
        -------
        ndarray, shape (len(rows), *F, *H)
            One pairing per component of f and h at each requested vertex.
        """
        f, h = asarray(f, self._rho), asarray(h, self._rho)
        if f.shape[:1] != self._rho.shape or h.shape[:1] != self._rho.shape:
            raise ValueError("Both functions need one value per vertex")
        if is_torch(self._rho):
            return self._transition.gamma(f, h, rows, use_mean_centres, block_bytes)
        all_rows = rows is None
        rows = self._rows(rows)
        transition = self._transition if all_rows else self._transition[rows]
        return _graph_pairing(
            f, h, transition, rows, self._rho[rows], use_mean_centres, block_bytes
        )

    def gamma2(self, f, h=None, *, rows=None):
        """
        Compare the change in Γ with the effect of diffusing each function.

        2Γ₂(f, h) = LΓ(f, h) − Γ(Lf, h) − Γ(f, Lh).

        Supply scalar functions of shape (n,). Omitting h gives Γ₂(f, f).
        Returns one scalar per vertex in rows, or all n values by default.
        Here Γ always uses increments from the starting vertex.
        """
        f = asarray(f, self._rho)
        h = f if h is None else asarray(h, self._rho)
        if f.shape != self._rho.shape or h.shape != self._rho.shape:
            raise ValueError("Expected one scalar per vertex")
        if is_torch(self._rho):
            return self._transition.gamma2(f, h, rows)
        rows = self._rows(rows)

        # The outer step needs Lf, Lh and Γ at the centres and their neighbours.
        # Computing these three quantities reaches one further step out.
        transition = self._transition[rows]
        neighbourhood = np.union1d(rows, transition.indices)
        centres = np.searchsorted(neighbourhood, rows)
        local = transition[:, neighbourhood]
        Lf = self.generator(f, rows=neighbourhood)
        Lh = Lf if h is f else self.generator(h, rows=neighbourhood)
        gamma = self.gamma(f, h, rows=neighbourhood)
        rho = self._rho[rows]

        # Index both ends of each step within the local array.
        i = np.repeat(centres, np.diff(local.indptr))
        j = local.indices

        def pair(u, v):
            # Sum the weighted products over each nonempty transition row.
            products = (u[j] - u[i]) * (v[j] - v[i])
            return np.add.reduceat(local.data * products, local.indptr[:-1]) / (2 * rho)

        local_f = f[neighbourhood].astype(Lf.dtype, copy=False)
        local_h = h[neighbourhood].astype(Lh.dtype, copy=False)
        L_gamma = (local @ gamma - gamma[centres]) / rho
        return (L_gamma - pair(Lf, local_h) - pair(local_f, Lh)) / 2

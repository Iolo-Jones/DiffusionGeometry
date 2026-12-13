"""Evaluate the carré du champ directly on sparse graph neighbourhoods."""

import numpy as np
from scipy import sparse


class SparseWalk:
    """A finite walk with P[i, j] the probability of stepping from i to j.

    Supply a square sparse transition matrix. With adjacency=True the input
    contains nonnegative edge weights instead. Each row is then normalised
    and a vertex with no outgoing edges holds its position. The matrix shape
    includes all vertices, even isolated ones. Optional positive bandwidths
    give one scale per vertex.

    No immersion or function basis is needed. For example, on a path:

    >>> walk = SparseWalk(sparse.diags([1., 1.], [-1, 1], shape=(3, 3)), adjacency=True)
    >>> walk.gamma([0, 1, 2], [0, 1, 2], rows=[1])
    array([0.5])
    """

    def __init__(self, matrix, *, adjacency=False, bandwidths=None):
        if (
            not sparse.issparse(matrix)
            or matrix.ndim != 2
            or matrix.shape[0] != matrix.shape[1]
        ):
            raise ValueError("Expected a square sparse matrix")
        n = matrix.shape[0]
        weights = matrix.tocoo()
        if (
            np.iscomplexobj(weights.data)
            or not np.isfinite(weights.data).all()
            or np.any(weights.data < 0)
        ):
            raise ValueError("Weights must be real, finite and nonnegative")

        # Convert before summing duplicate entries to avoid integer overflow.
        p = sparse.csr_matrix(weights.astype(float), copy=True)
        p.sum_duplicates()
        p.eliminate_zeros()
        totals = np.asarray(p.sum(axis=1)).ravel()
        if not np.isfinite(totals).all():
            raise ValueError("Row sums must be finite")
        if not adjacency and not np.allclose(totals, 1, rtol=1e-6, atol=0):
            raise ValueError("Transition rows must sum to one")

        # For a validated transition matrix this only corrects roundoff.
        # Empty rows contribute no stored entries to the division.
        p.data /= np.repeat(totals, np.diff(p.indptr))
        if np.any(totals == 0):
            p += sparse.diags((totals == 0).astype(float))
        self._p = p

        rho = np.ones(n) if bandwidths is None else np.array(bandwidths, dtype=float)
        if rho.shape != (n,) or not np.isfinite(rho).all() or np.any(rho <= 0):
            raise ValueError("Expected a finite positive bandwidth per vertex")
        self._rho = rho

    def _rows(self, rows):
        n = self._p.shape[0]
        if rows is None:
            return np.arange(n)
        rows = np.asarray(rows)
        if rows.ndim != 1 or (rows.size and rows.dtype.kind not in "iu"):
            raise ValueError("Expected a one-dimensional sequence of vertex indices")
        if np.any(rows < 0) or np.any(rows >= n):
            raise ValueError("Vertex index out of range")
        return rows.astype(np.intp, copy=False)

    def edge_rates(self):
        """Return a CSR copy of the off-diagonal weights in uncentred Gamma."""
        rates = self._p.copy()
        rates.data /= np.repeat(2 * self._rho, np.diff(rates.indptr))
        rates.setdiag(0)
        rates.eliminate_zeros()
        return rates

    def generator(self, f, *, rows=None):
        """Apply L = (P - I) / rho to a scalar function on the vertices."""
        values = np.asarray(f)
        if values.shape != self._rho.shape:
            raise ValueError("Expected one scalar per vertex")
        rows = self._rows(rows)
        return (self._p[rows] @ values - values[rows]) / self._rho[rows]

    def gamma2(self, f, h=None, *, rows=None):
        """Iterated uncentred pairing for scalar functions on a two-step neighbourhood.

        Computes (L Gamma(f,h) - Gamma(Lf,h) - Gamma(f,Lh)) / 2.
        Omitting h gives the quadratic form. No curvature bound is assumed.
        """
        f = np.asarray(f)
        h = f if h is None else np.asarray(h)
        if f.shape != self._rho.shape or h.shape != self._rho.shape:
            raise ValueError("Expected one scalar per vertex")
        rows = self._rows(rows)
        # Lf, Lh and Gamma are needed only at these centres and their neighbours.
        walk = self._p[rows]
        local = np.union1d(rows, walk.indices)
        centres = np.searchsorted(local, rows)
        walk = walk[:, local]
        lf = self.generator(f, rows=local)
        lh = lf if h is f else self.generator(h, rows=local)
        pairing = self.gamma(f, h, rows=local)
        result = walk @ pairing - pairing[centres]
        for k, i in enumerate(centres):
            sl = slice(walk.indptr[k], walk.indptr[k + 1])
            j = walk.indices[sl]
            dx = f[local[j]] - f[local[i]].astype(lf.dtype)
            dy = h[local[j]] - h[local[i]].astype(lh.dtype)
            cross = (lf[j] - lf[i]) * dy + dx * (lh[j] - lh[i])
            result[k] -= (walk.data[sl] @ cross) / 2
        return result / (2 * self._rho[rows])

    def gamma(self, f, h, *, rows=None, use_mean_centres=False):
        """Pair increments about the current vertex or the neighbourhood mean.

        Functions have shape (n, ...). For each requested vertex i return
        the average outer product of the increments divided by 2 * rho[i].
        The result has shape (len(rows), *f.shape[1:], *h.shape[1:]).
        Supply a sequence of indices to visit only those neighbourhoods,
        preserving order and repetitions. The default visits every vertex.
        """
        p = self._p
        n = p.shape[0]
        f, h = np.asarray(f), np.asarray(h)
        if f.shape[:1] != (n,) or h.shape[:1] != (n,):
            raise ValueError("Both functions need one value per vertex")
        rows = self._rows(rows)

        dtype = np.result_type(f.dtype, h.dtype, float)
        shape = f.shape[1:] + h.shape[1:]
        result = np.empty((len(rows),) + shape, dtype=dtype)
        for k, i in enumerate(rows):
            start, stop = p.indptr[i:i + 2]
            j = p.indices[start:stop]
            w = p.data[start:stop]

            # Flatten only this neighbourhood. Multiplying the two difference
            # matrices directly avoids one outer product per edge in memory.
            x = f[j].astype(dtype, copy=False).reshape(len(j), -1)
            y = h[j].astype(dtype, copy=False).reshape(len(j), -1)
            dx = x - (w @ x if use_mean_centres else f[i].ravel())
            dy = y - (w @ y if use_mean_centres else h[i].ravel())
            gram = dx.T @ (w[:, None] * dy)
            result[k] = gram.reshape(shape) / (2 * self._rho[i])
        return result

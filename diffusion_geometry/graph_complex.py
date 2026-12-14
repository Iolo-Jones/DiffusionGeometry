"""Sparse triangle complex of a reversible finite walk."""

import numpy as np
from scipy import sparse

from .core.diffusion.sparse_walk import SparseWalk


def _triangles(edges, n):
    """List each triangle once by intersecting the forward neighbour sets."""
    higher = [set() for _ in range(n)]
    for i, j in edges:
        higher[i].add(j)
    return np.asarray([
        (i, j, k)
        for i, j in edges
        for k in sorted(higher[i] & higher[j])
    ], dtype=np.intp).reshape(-1, 3)


def _incidence(columns, signs, width):
    """Build a sparse matrix with the same pattern of signs in every row."""
    rows = np.repeat(np.arange(len(columns)), len(signs))
    values = np.tile(signs, len(columns))
    return sparse.csr_matrix(
        (values, (rows, columns.ravel())), shape=(len(columns), width), dtype=float
    )


class GraphComplex:
    """Vertex functions, directed edge fields and triangle forms.

    Construct from symmetric sparse adjacency, or supply a SparseWalk and
    positive vertex masses satisfying detailed balance for its uncentred
    edge rates. Holding steps affect normalisation but contribute no edges.

    Each edge i < j has two consecutive entries (i,j), (j,i) in
    directed_edges. Each triangle i < j < k has three entries, based at
    i, j and k in cyclic orientation. weights[r] gives the squared norms
    of the coordinate vectors in degree r. Open wedges are excluded so
    the differential depends only on the edge field.
    """

    @classmethod
    def from_adjacency(cls, adjacency):
        """Use normalised degrees, giving each isolated vertex a unit loop."""
        walk = SparseWalk(adjacency, adjacency=True)
        a = sparse.csr_matrix(adjacency, dtype=float)
        if (a != a.T).nnz:
            raise ValueError("Expected symmetric adjacency")
        degrees = np.asarray(a.sum(axis=1)).ravel()
        degrees[degrees == 0] = 1
        return cls(walk, measure=degrees / degrees.sum())

    def __init__(self, walk: SparseWalk, *, measure):
        rates = walk.edge_rates()
        n = rates.shape[0]
        mu = np.asarray(measure)
        if (
            n == 0 or mu.shape != (n,) or mu.dtype.kind not in "iuf"
            or not np.isfinite(mu).all() or np.any(mu <= 0)
        ):
            raise ValueError("Expected one finite positive mass per vertex")
        mu = mu.astype(float)

        # The coefficient of an increment pair is P[i,j] / (2 rho[i]).
        entries = rates.tocoo()
        rate = dict(zip(zip(entries.row, entries.col), entries.data))
        if any((j, i) not in rate for i, j in rate):
            raise ValueError("Detailed balance requires reciprocal edges")
        self.edges = np.asarray(
            sorted((i, j) for i, j in rate if i < j), dtype=np.intp
        ).reshape(-1, 2)
        self.directed_edges = np.stack(
            (self.edges, self.edges[:, ::-1]), axis=1
        ).reshape(-1, 2)
        w1 = np.array([mu[i] * rate[i, j] for i, j in self.directed_edges])
        if not np.allclose(w1[::2], w1[1::2], rtol=1e-10, atol=0):
            raise ValueError("Vertex masses do not satisfy detailed balance")

        self.triangles = _triangles(self.edges, n)
        index = {(i, j): r for r, (i, j) in enumerate(self.directed_edges)}
        boundaries, w2 = [], []
        for i, j, k in self.triangles:
            # Forward circulation minus reverse circulation is twice the
            # simplicial coboundary on antisymmetric fields.
            boundary = [index[i, j], index[j, k], index[k, i],
                        index[j, i], index[k, j], index[i, k]]
            for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
                boundaries.append(boundary)
                w2.append(mu[a] * rate[a, b] * rate[a, c])

        self.weights = (mu, w1, np.array(w2))
        if any(not np.all(np.isfinite(w) & (w > 0)) for w in self.weights):
            raise ValueError("Edge and triangle weights must be positive and finite")
        d0 = _incidence(self.directed_edges, [-1, 1], n)
        d1 = _incidence(
            np.asarray(boundaries, dtype=np.intp), [1, 1, 1, -1, -1, -1], len(w1)
        )
        self._d = (d0, d1)

    def d(self, k):
        """Return the CSR differential from degree k to k+1."""
        if k not in (0, 1):
            raise ValueError("The differential starts in degree 0 or 1")
        return self._d[k]

    def codifferential(self, k):
        """Return the weighted adjoint from degree k to k-1."""
        if k not in (1, 2):
            raise ValueError("The codifferential starts in degree 1 or 2")
        adjoint = self.d(k - 1).T.multiply(self.weights[k][None, :])
        return adjoint.multiply(1 / self.weights[k - 1][:, None]).tocsr()

    def laplacian(self, k):
        """Return the nonnegative Hodge Laplacian in the weighted metric.

        Degree zero is minus the walk generator. Degree two is the top
        degree of this truncated complex, even when larger cliques exist.
        """
        if k == 0:
            return self.codifferential(1) @ self.d(0)
        if k == 1:
            return self.d(0) @ self.codifferential(1) + self.codifferential(2) @ self.d(1)
        if k == 2:
            return self.d(1) @ self.codifferential(2)
        raise ValueError("Expected degree 0, 1 or 2")

    def split_edges(self, alpha):
        """Return antisymmetric and symmetric parts in directed edge order.

        The symmetric part is harmonic. Additional harmonic fields can
        occur in the antisymmetric part, for example on an unfilled cycle.
        """
        alpha = np.asarray(alpha)
        if alpha.shape[:1] != self.weights[1].shape:
            raise ValueError("Expected one value per directed edge")
        pairs = alpha.reshape(len(self.edges), 2, *alpha.shape[1:])
        reverse = pairs[:, ::-1].reshape(alpha.shape)
        return 0.5 * alpha - 0.5 * reverse, 0.5 * alpha + 0.5 * reverse

    def pullback_matrices(self, target, indices):
        """CSR pullbacks from target to self in degrees zero, one and two.

        Each source edge must collapse or map to a target edge. A collapsed
        simplex contributes zero. On triangles the mapped base vertex chooses
        the component and the cyclic order determines its sign.
        """
        from .maps import _indices

        sigma = _indices(indices, len(self.weights[0]), len(target.weights[0]))
        functions = _incidence(sigma[:, None], [1], len(target.weights[0]))
        lookup = {tuple(edge): j for j, edge in enumerate(target.directed_edges)}
        rows, cols = [], []
        for row, (a, b) in enumerate(sigma[self.directed_edges]):
            if a != b:
                if (a, b) not in lookup:
                    raise ValueError("A source edge maps to a missing target edge.")
                rows.append(row)
                cols.append(lookup[a, b])
        edges = sparse.csr_matrix(
            (np.ones(len(rows)), (rows, cols)),
            shape=(len(self.weights[1]), len(target.weights[1])),
        )

        lookup = {tuple(face): j for j, face in enumerate(target.triangles)}
        rows, cols, signs = [], [], []
        for row, image in enumerate(sigma[self.triangles]):
            if len(set(image)) < 3:
                continue
            face = sorted(image)
            offset = 3 * lookup[tuple(face)]
            order = [face.index(vertex) for vertex in image]
            sign = 1 if (order[1] - order[0]) % 3 == 1 else -1
            for k in range(3):
                rows.append(3 * row + k)
                cols.append(offset + order[k])
                signs.append(sign)
        triangles = sparse.csr_matrix(
            (signs, (rows, cols)),
            shape=(len(self.weights[2]), len(target.weights[2])), dtype=float
        )
        return functions, edges, triangles

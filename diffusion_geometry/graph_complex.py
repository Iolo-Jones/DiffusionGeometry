"""Differentiation on the vertices, directed edges and triangles of a graph."""

import numpy as np
from scipy import sparse

from ._array import asarray, is_torch, namespace
from .core.diffusion.sparse_walk import SparseWalk
from .utils.indices import validate_indices


def _triangles(edges, n):
    """
    List the triangles i < j < k of a graph, in lexicographic order.

    edges : array of undirected edges (i, j) with i < j, sorted lexicographically.
    """
    # Point each edge towards its endpoint of higher degree. A hub then has
    # few outgoing edges, so the number of two-step paths a → b → c below
    # stays near E^(3/2) instead of growing with the square of the hub degree.
    degree = np.bincount(edges.ravel(), minlength=n)
    rank = np.lexsort((np.arange(n), degree)).argsort()
    i, j = edges.T
    flip = rank[i] > rank[j]
    a, b = np.where(flip, j, i), np.where(flip, i, j)
    order = np.argsort(a, kind="stable")
    a, b = a[order], b[order]
    starts = np.searchsorted(a, np.arange(n + 1))

    # Follow each edge a → b by every edge b → c out of b.
    counts = starts[b + 1] - starts[b]
    first = np.repeat(np.arange(len(a)), counts)
    offsets = np.arange(len(first)) - np.repeat(np.cumsum(counts) - counts, counts)
    second = starts[b][first] + offsets
    a, b, c = a[first], b[first], b[second]

    # Keep the paths closed by an edge between a and c.
    keys = i * n + j
    closing = np.minimum(a, c) * n + np.maximum(a, c)
    closed = np.isin(closing, keys)
    faces = np.sort(np.column_stack((a, b, c))[closed], axis=1)
    return faces[np.lexsort(faces.T[::-1])].astype(np.intp).reshape(-1, 3)


def _incidence(columns, signs, width):
    """Put the same signs in each row at the indicated column indices."""
    rows = np.repeat(np.arange(len(columns)), len(signs))
    values = np.tile(signs, len(columns))
    return sparse.csr_matrix(
        (values, (rows, columns.ravel())), shape=(len(columns), width), dtype=float
    )


class GraphComplex:
    """
    Exterior calculus on the vertices, edges and triangles of a graph.

    Functions live on vertices, 1-forms on directed edges and 2-forms on
    triangles. The random walk supplies the inner products, so that
    ‖d₀f‖² = ∫ Γ(f, f) dμ and the function Laplacian is minus the walk
    generator.

    A 1-form α has a separate value on each direction of an edge,
    α(i, j) and α(j, i). Its gradient part only depends on the difference
    α(i, j) - α(j, i), so the exterior derivative d₁ sums that difference
    around each triangle. A gradient d₀f has zero circulation, d₁d₀ = 0.
    Only triangles whose three edges exist are used.

    Parameters
    ----------
    walk : SparseWalk
        A walk on n vertices with reciprocal edges. Write aᵢⱼ = P[i, j]/(2ρᵢ)
        for its coefficients in the uncentred carré du champ.
    measure : array, shape (n,)
        Positive vertex masses μᵢ satisfying detailed balance μᵢaᵢⱼ = μⱼaⱼᵢ.
        For symmetric edge weights, use from_adjacency to choose these masses.

    Attributes
    ----------
    edges, directed_edges : arrays, shapes (E, 2) and (2E, 2)
        Each edge i < j has two consecutive readings (i,j), (j,i).
        A function difference changes sign on reversal. A general field
        need not, so both readings matter.
    triangles : array, shape (T, 3)
        Each triangle i < j < k gives three components of a 2-form,
        based at i, j and k respectively in cyclic order.
    weights : tuple of arrays, lengths n, 2E and 3T
        In degree k, the squared norm is Σᵣ weights[k][r] |α[r]|².
    """

    @classmethod
    def from_adjacency(cls, adjacency):
        """
        Build the complex from a symmetric sparse matrix A of edge weights.

        At vertex i the walk chooses j with probability A[i,j]/degree(i).
        Normalised degrees then give detailed balance. We give each isolated
        vertex a unit loop so it has positive mass and stays in place.
        """
        walk = SparseWalk(adjacency, adjacency=True)
        if is_torch(adjacency):
            a = adjacency.to_sparse_coo().coalesce()
            reverse = a.t().coalesce()
            xp = namespace(a)
            if not xp.equal(a.indices(), reverse.indices()) or not xp.equal(a.values(), reverse.values()):
                raise ValueError("Expected symmetric adjacency")
            degrees = walk._transition.degrees
            return cls(walk, measure=degrees / degrees.sum())
        adjacency = sparse.csr_matrix(adjacency, dtype=float)
        if (adjacency != adjacency.T).nnz:
            raise ValueError("Expected symmetric adjacency")
        degrees = np.asarray(adjacency.sum(axis=1)).ravel()
        degrees[degrees == 0] = 1
        return cls(walk, measure=degrees / degrees.sum())

    def __init__(self, walk: SparseWalk, *, measure):
        rates = walk.edge_rates()
        n = rates.shape[0]
        xp = namespace(rates)
        if is_torch(rates):
            from . import _torch_graph

            mu, self.edges, self.directed_edges, edge_rates = _torch_graph.complex_data(rates, measure)
            self.triangles = _torch_graph.triangles(self.edges, n)
        else:
            mu = np.asarray(measure)
            if (
                n == 0 or mu.shape != (n,) or mu.dtype.kind not in "iuf"
                or not np.isfinite(mu).all() or np.any(mu <= 0)
            ):
                raise ValueError("Expected one finite positive mass per vertex")
            mu = mu.astype(float)

            # A holding step has zero increment. edge_rates omits these loops.
            support = rates.astype(bool)
            if (support != support.T).nnz:
                raise ValueError("Detailed balance requires reciprocal edges")
            self.edges = np.column_stack(sparse.triu(rates, k=1, format="csr").nonzero())
            self.directed_edges = np.stack(
                (self.edges, self.edges[:, ::-1]), axis=1
            ).reshape(-1, 2)

            # Integrating Γ(f,f) assigns weight μᵢaᵢⱼ to |f(j) − f(i)|².
            i, j = self.directed_edges.T
            edge_rates = np.asarray(rates[i, j]).ravel() if i.size else np.empty(0)
            self.triangles = _triangles(self.edges, n)
            # Number edges from one in the sparse lookup, reserving zero for gaps.
            self._edge_numbers = sparse.csr_matrix(
                (np.arange(1, len(i) + 1), (i, j)), shape=(n, n)
            )

        edge_weights = mu[self.directed_edges[:, 0]] * edge_rates
        tolerance = max(1e-10, 8 * xp.finfo(mu.dtype).eps)
        if not xp.allclose(edge_weights[::2], edge_weights[1::2], rtol=tolerance, atol=0):
            raise ValueError("Vertex masses do not satisfy detailed balance")

        # Follow i → j → k → i. Each reverse edge is adjacent to its partner.
        a = self.triangles
        b = xp.roll(a, -1, 1)
        if is_torch(rates):
            forward = _torch_graph.edge_columns(self.edges, n, a, b)
        else:
            forward = self._edge_columns(a.ravel(), b.ravel()).reshape(-1, 3)
        reverse = forward ^ 1
        boundaries = xp.column_stack((forward, reverse))
        if is_torch(rates):
            boundaries = boundaries.repeat_interleave(3, dim=0)
        else:
            boundaries = boundaries.repeat(3, axis=0)

        # At each base multiply the rates towards the other two vertices.
        outgoing = edge_rates[forward]
        backward = xp.roll(edge_rates[reverse], 1, 1)
        triangle_weights = mu[a] * outgoing * backward
        self.weights = (mu, edge_weights, triangle_weights.ravel())
        if any(not (xp.isfinite(w) & (w > 0)).all() for w in self.weights):
            raise ValueError("Edge and triangle weights must be positive and finite")

        # d₀ takes a difference. d₁ subtracts reverse from forward circulation.
        signs = [1, 1, 1, -1, -1, -1]
        if is_torch(rates):
            d0 = _torch_graph.incidence(self.directed_edges, [-1, 1], n, mu)
            d1 = _torch_graph.incidence(boundaries, signs, len(edge_weights), mu)
        else:
            d0 = _incidence(self.directed_edges, [-1, 1], n)
            d1 = _incidence(boundaries, signs, len(edge_weights))
        self._d = (d0, d1)

    def _edge_columns(self, i, j):
        if not i.size:
            return np.empty(0, dtype=np.intp)
        numbers = np.asarray(self._edge_numbers[i, j]).ravel()
        if np.any(numbers == 0):
            raise ValueError("A source edge maps to a missing target edge.")
        return numbers - 1

    def _triangle_numbers(self, faces):
        """Positions in self.triangles of the sorted triangles `faces`."""
        # A sorted triangle (a, b, c) is determined by its edge (a, b) and c.
        def keys(t):
            return self._edge_columns(t[:, 0], t[:, 1]) // 2 * len(self.weights[0]) + t[:, 2]

        own = keys(self.triangles)
        query = keys(faces)
        position = np.searchsorted(own, query)
        if np.any(position == len(own)) or np.any(own[position] != query):
            raise ValueError("A source triangle maps to a missing target triangle.")
        return position

    def d(self, k):
        """
        Return the sparse matrix of dₖ from degree k to degree k+1.

        k = 0: (d₀f)(i,j) = f(j) − f(i). Shape (2E, n).
        k = 1: (d₁α)(i,j,k) sums α(i,j) − α(j,i) cyclically.
        Shape (3T, 2E). Thus d₁d₀ = 0 by telescoping.
        """
        if k not in (0, 1):
            raise ValueError("The differential starts in degree 0 or 1")
        return self._d[k]

    def codifferential(self, k):
        """
        Return the sparse adjoint δₖ from degree k to k−1, for k = 1 or 2.

        With Wₖ = diag(weights[k]), δₖ = Wₖ₋₁⁻¹ dₖ₋₁ᵀ Wₖ.
        This makes ⟨dα, β⟩ₖ = ⟨α, δβ⟩ₖ₋₁ in the weighted inner products.
        """
        if k not in (1, 2):
            raise ValueError("The codifferential starts in degree 1 or 2")
        if is_torch(self.weights[0]):
            from ._torch_graph import adjoint

            return adjoint(self.d(k - 1), self.weights[k - 1], self.weights[k])
        adjoint = self.d(k - 1).T.multiply(self.weights[k][None, :])
        return adjoint.multiply(1 / self.weights[k - 1][:, None]).tocsr()

    def laplacian(self, k):
        """
        Return the square sparse matrix Δₖ = dδ + δd on degree k.

        For functions (k = 0), Δ₀ is minus the walk generator. For edge
        fields (k = 1), both terms contribute. The complex stops at
        triangles (k = 2), so only dδ remains there.
        """
        if k == 0:
            return self.codifferential(1) @ self.d(0)
        if k == 1:
            return self.d(0) @ self.codifferential(1) + self.codifferential(2) @ self.d(1)
        if k == 2:
            return self.d(1) @ self.codifferential(2)
        raise ValueError("Expected degree 0, 1 or 2")

    def split_edges(self, alpha):
        """
        Split an edge field α of shape (2E, ...) into two arrays of that shape.

        Return (α − Rα)/2 and (α + Rα)/2, where R reverses each edge.
        The symmetric part is harmonic. An unfilled cycle can contribute
        further harmonic fields in the antisymmetric part.
        """
        alpha = asarray(alpha, self.weights[0])
        if alpha.shape[:1] != self.weights[1].shape:
            raise ValueError("Expected one value per directed edge")
        pairs = alpha.reshape(len(self.edges), 2, *alpha.shape[1:])
        reverse = (pairs.flip(1) if is_torch(alpha) else pairs[:, ::-1]).reshape(alpha.shape)
        return 0.5 * alpha - 0.5 * reverse, 0.5 * alpha + 0.5 * reverse

    def pullback_matrices(self, target, indices):
        """
        Pull functions and forms back along a vertex map σ from self to target.

        Parameters
        ----------
        target : GraphComplex
            The graph carrying the functions and forms to pull back.
        indices : integer array, shape (n,)
            indices[i] = σ(i), the target vertex corresponding to source i.
            Every source edge must collapse to a point or map to a target edge.

        Returns
        -------
        tuple of three sparse matrices
            In degrees 0, 1 and 2, rows index source components and columns
            index target components. Each matrix reads the value at the
            image, e.g. (σ*α)(i,j) = α(σ(i),σ(j)). Collapsed edges and
            triangles give zero. Reversing a triangle changes its sign.
        """
        if is_torch(self.weights[0]):
            from ._torch_graph import pullback

            return pullback(self, target, indices)
        sigma = validate_indices(indices, len(self.weights[0]), len(target.weights[0]))
        functions = _incidence(sigma[:, None], [1], len(target.weights[0]))

        i, j = sigma[self.directed_edges].T
        rows = np.flatnonzero(i != j)
        columns = target._edge_columns(i[rows], j[rows])
        edges = sparse.csr_matrix(
            (np.ones(len(rows)), (rows, columns)),
            shape=(len(self.weights[1]), len(target.weights[1])),
        )

        # A triangle collapses when two of its images agree.
        images = sigma[self.triangles]
        faces = np.sort(images, axis=1)
        keep = np.flatnonzero((np.diff(faces, axis=1) > 0).all(axis=1))
        indices = target._triangle_numbers(faces[keep])

        # The rank of each image in its sorted triple gives the target base.
        # Cyclic permutations preserve orientation and reversals flip it.
        order = images[keep].argsort(axis=1).argsort(axis=1)
        signs = np.where((order[:, 1] - order[:, 0]) % 3 == 1, 1., -1.)
        rows = 3 * keep[:, None] + np.arange(3)
        columns = 3 * indices[:, None] + order
        triangles = sparse.csr_matrix(
            (signs.repeat(3), (rows.ravel(), columns.ravel())),
            shape=(len(self.weights[2]), len(target.weights[2])),
        )
        return functions, edges, triangles

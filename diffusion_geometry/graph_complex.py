"""Differentiation on the vertices, directed edges and triangles of a graph.

The same code runs on NumPy/SciPy and on torch: matrices are SciPy CSR or
torch sparse COO, following the type of the walk.
"""

from ._array import (
    arange,
    asarray,
    find_sorted,
    index_sum,
    namespace,
    ones,
    repeat,
    sort_rows,
    sparse_entries,
    sparse_matrix,
)
from .core.diffusion.sparse_walk import SparseWalk
from .utils.indices import validate_indices


def _triangles(edges, n):
    """
    List the triangles i < j < k of a graph, in lexicographic order.

    edges : array of undirected edges (i, j) with i < j, sorted lexicographically.
    """
    xp = namespace(edges)
    # Point each edge towards its endpoint of higher degree. A hub then has
    # few outgoing edges, so the number of two-step paths a → b → c below
    # stays near E^(3/2) instead of growing with the square of the hub degree.
    degree = xp.bincount(edges.ravel(), minlength=n)
    i, j = edges.T
    flip = degree[i] * n + i > degree[j] * n + j
    a, b = xp.where(flip, j, i), xp.where(flip, i, j)
    order = (a * n + b).argsort()
    a, b = a[order], b[order]
    starts = xp.searchsorted(a, arange(n + 1, like=a))

    # Follow each edge a → b by every edge b → c out of b.
    counts = starts[b + 1] - starts[b]
    first = repeat(arange(len(a), like=a), counts)
    offsets = arange(len(first), like=a) - repeat(counts.cumsum(0) - counts, counts)
    second = starts[b][first] + offsets
    a, b, c = a[first], b[first], b[second]

    # Keep the paths closed by an edge between a and c.
    keys = i * n + j
    closed = xp.isin(xp.minimum(a, c) * n + xp.maximum(a, c), keys)
    faces = sort_rows(xp.stack((a, b, c), 1)[closed])

    # Sort lexicographically: (i, j) by its edge rank, then k.
    rank = xp.searchsorted(keys, faces[:, 0] * n + faces[:, 1])
    return faces[(rank * n + faces[:, 2]).argsort()]


def _incidence(columns, signs, width):
    """Sparse matrix whose row r holds signs[t] in column columns[r, t]."""
    rows = repeat(arange(len(columns), like=columns), len(signs))
    values = namespace(signs).tile(signs, (len(columns),))
    return sparse_matrix(rows, columns.ravel(), values, (len(columns), width))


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
        n = adjacency.shape[0]
        i, j, a = sparse_entries(adjacency)
        # A stored zero is not an edge, so its transpose may be missing.
        i, j, a = i[a != 0], j[a != 0], a[a != 0]
        transpose = find_sorted(i * n + j, j * n + i)
        if transpose is None or (a[transpose] != a).any():
            raise ValueError("Expected symmetric adjacency")
        degrees = index_sum(a, i, n)
        degrees = namespace(degrees).where(degrees == 0, 1, degrees)
        return cls(walk, measure=degrees / degrees.sum())

    def __init__(self, walk: SparseWalk, *, measure):
        # Coefficients a_ij = P[i, j] / (2ρ_i) of the walk, without loops.
        rate_matrix = walk.edge_rates()
        n = rate_matrix.shape[0]
        i, j, rates = sparse_entries(rate_matrix)
        xp = namespace(rates)
        mu = 1.0 * asarray(measure, rates)
        if n == 0 or mu.shape != (n,) or not (xp.isfinite(mu) & (mu > 0)).all():
            raise ValueError("Expected one finite positive mass per vertex")

        # Store each edge i < j twice, as (i, j) and then (j, i).
        self._n = n
        reverse = find_sorted(i * n + j, j * n + i)
        if reverse is None:
            raise ValueError("Detailed balance requires reciprocal edges")
        upper = i < j
        self.edges = xp.stack((i[upper], j[upper]), 1)
        self.directed_edges = xp.stack((self.edges, self.edges[:, [1, 0]]), 1).reshape(-1, 2)
        self._edge_keys = i[upper] * n + j[upper]
        edge_rates = xp.stack((rates[upper], rates[reverse[upper]]), 1).reshape(-1)

        # Integrating Γ(f,f) assigns weight μᵢaᵢⱼ to |f(j) − f(i)|².
        edge_weights = mu[self.directed_edges[:, 0]] * edge_rates
        tolerance = max(1e-10, 8 * xp.finfo(mu.dtype).eps)
        if not xp.allclose(edge_weights[::2], edge_weights[1::2], rtol=tolerance, atol=0):
            raise ValueError("Vertex masses do not satisfy detailed balance")

        # Follow i → j → k → i. Each reverse edge is adjacent to its partner.
        self.triangles = _triangles(self.edges, n)
        a = self.triangles
        forward = self._edge_columns(a, xp.roll(a, -1, 1))  # [T, 3]
        reverse = forward ^ 1

        # At each base multiply the rates towards the other two vertices.
        outgoing = edge_rates[forward]
        backward = xp.roll(edge_rates[reverse], 1, 1)
        triangle_weights = mu[a] * outgoing * backward
        self.weights = (mu, edge_weights, triangle_weights.ravel())
        if any(not (xp.isfinite(w) & (w > 0)).all() for w in self.weights):
            raise ValueError("Edge and triangle weights must be positive and finite")

        # d₀ takes a difference. d₁ subtracts reverse from forward circulation,
        # with one row for each of the three bases of a triangle.
        boundaries = repeat(xp.concatenate((forward, reverse), 1), 3)
        d0 = _incidence(self.directed_edges, asarray([-1.0, 1.0], mu), n)
        d1 = _incidence(boundaries, asarray([1.0, 1, 1, -1, -1, -1], mu), len(edge_weights))
        self._d = (d0, d1)

    def _edge_columns(self, i, j):
        """Columns of the directed edges (i, j). Edge r occupies 2r and 2r + 1."""
        xp = namespace(i)
        rank = find_sorted(self._edge_keys, xp.minimum(i, j) * self._n + xp.maximum(i, j))
        if rank is None:
            raise ValueError("A source edge maps to a missing target edge.")
        return 2 * rank + (i > j)

    def _triangle_numbers(self, faces):
        """Positions in self.triangles of the sorted triangles `faces`."""
        # A sorted triangle (a, b, c) is determined by its edge (a, b) and c.
        def keys(t):
            return self._edge_columns(t[:, 0], t[:, 1]) // 2 * self._n + t[:, 2]

        position = find_sorted(keys(self.triangles), keys(faces))
        if position is None:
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
        rows, cols, values = sparse_entries(self.d(k - 1))
        values = values * self.weights[k][rows] / self.weights[k - 1][cols]
        shape = self.d(k - 1).shape
        return sparse_matrix(cols, rows, values, (shape[1], shape[0]))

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
        # Directed edges come in pairs 2r, 2r + 1, so R swaps the last bit.
        reverse = alpha[arange(len(alpha), like=self.edges) ^ 1]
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
        mu = self.weights[0]
        xp = namespace(mu)
        shapes = [(len(w), len(v)) for w, v in zip(self.weights, target.weights)]
        sigma = validate_indices(indices, len(mu), len(target.weights[0]), like=mu)
        functions = _incidence(sigma[:, None], asarray([1.0], mu), shapes[0][1])

        i, j = sigma[self.directed_edges].T
        rows = xp.where(i != j)[0]
        columns = target._edge_columns(i[rows], j[rows])
        edges = sparse_matrix(rows, columns, ones(len(rows), like=mu), shapes[1])

        # A triangle collapses when two of its images agree.
        images = sigma[self.triangles]
        faces = sort_rows(images)
        keep = xp.where((faces[:, 1:] > faces[:, :-1]).all(1))[0]
        indices = target._triangle_numbers(faces[keep])

        # The rank of each image in its sorted triple gives the target base.
        # Cyclic permutations preserve orientation and reversals flip it.
        order = images[keep].argsort(1).argsort(1)
        signs = asarray(xp.where((order[:, 1] - order[:, 0]) % 3 == 1, 1.0, -1.0), mu)
        rows = 3 * keep[:, None] + arange(3, like=keep)
        columns = 3 * indices[:, None] + order
        triangles = sparse_matrix(rows.ravel(), columns.ravel(), repeat(signs, 3), shapes[2])
        return functions, edges, triangles

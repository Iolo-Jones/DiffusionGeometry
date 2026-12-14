"""Differentiation on the vertices, directed edges and triangles of a graph."""

import numpy as np
from scipy import sparse

from .core.diffusion.sparse_walk import SparseWalk
from .utils.indices import validate_indices


def _triangles(edges, n):
    """For each edge i < j, find common neighbours k > j to avoid repeats."""
    higher_neighbours = [set() for _ in range(n)]
    for i, j in edges:
        higher_neighbours[i].add(j)
    triangles = [
        (i, j, k)
        for i, j in edges
        for k in sorted(higher_neighbours[i] & higher_neighbours[j])
    ]
    return np.asarray(triangles, dtype=np.intp).reshape(-1, 3)


def _incidence(columns, signs, width):
    """Put the same signs in each row at the indicated column indices."""
    rows = np.repeat(np.arange(len(columns)), len(signs))
    values = np.tile(signs, len(columns))
    return sparse.csr_matrix(
        (values, (rows, columns.ravel())), shape=(len(columns), width), dtype=float
    )


class GraphComplex:
    """
    Differentiate a function by taking differences along edges, then
    differentiate an edge field by measuring circulation around triangles.

    A path i—j—k gives us no reading on k—i unless that edge exists.
    Using only closed triangles makes the second operation depend entirely
    on available edge values. The circulation of a gradient is always zero.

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
        adjacency = sparse.csr_matrix(adjacency, dtype=float)
        if (adjacency != adjacency.T).nnz:
            raise ValueError("Expected symmetric adjacency")
        degrees = np.asarray(adjacency.sum(axis=1)).ravel()
        degrees[degrees == 0] = 1
        return cls(walk, measure=degrees / degrees.sum())

    def __init__(self, walk: SparseWalk, *, measure):
        rates = walk.edge_rates().tocoo()
        n = rates.shape[0]
        mu = np.asarray(measure)
        if (
            n == 0 or mu.shape != (n,) or mu.dtype.kind not in "iuf"
            or not np.isfinite(mu).all() or np.any(mu <= 0)
        ):
            raise ValueError("Expected one finite positive mass per vertex")
        mu = mu.astype(float)

        # A holding step has zero increment. edge_rates omits these loops.
        rate = {(i, j): a for i, j, a in zip(rates.row, rates.col, rates.data)}
        if any((j, i) not in rate for i, j in rate):
            raise ValueError("Detailed balance requires reciprocal edges")
        self.edges = np.asarray(
            sorted((i, j) for i, j in rate if i < j), dtype=np.intp
        ).reshape(-1, 2)
        self.directed_edges = np.stack(
            (self.edges, self.edges[:, ::-1]), axis=1
        ).reshape(-1, 2)

        # Integrating Γ(f,f) assigns weight μᵢaᵢⱼ to |f(j) − f(i)|².
        edge_weights = np.array([mu[i] * rate[i, j] for i, j in self.directed_edges])
        if not np.allclose(edge_weights[::2], edge_weights[1::2], rtol=1e-10, atol=0):
            raise ValueError("Vertex masses do not satisfy detailed balance")

        self.triangles = _triangles(self.edges, n)
        edge_index = {tuple(edge): r for r, edge in enumerate(self.directed_edges)}
        boundaries, triangle_weights = [], []
        for i, j, k in self.triangles:
            # Read the same cycle at all three bases. At a, the wedge of
            # the directions towards b and c has squared norm rate[a,b] × rate[a,c].
            forward = [edge_index[i, j], edge_index[j, k], edge_index[k, i]]
            reverse = [edge_index[j, i], edge_index[k, j], edge_index[i, k]]
            boundary = forward + reverse
            for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
                boundaries.append(boundary)
                triangle_weights.append(mu[a] * rate[a, b] * rate[a, c])

        self.weights = (mu, edge_weights, np.array(triangle_weights))
        if any(not np.all(np.isfinite(w) & (w > 0)) for w in self.weights):
            raise ValueError("Edge and triangle weights must be positive and finite")

        # d₀ takes a difference. d₁ subtracts reverse from forward circulation.
        d0 = _incidence(self.directed_edges, [-1, 1], n)
        d1 = _incidence(
            np.asarray(boundaries, dtype=np.intp), [1, 1, 1, -1, -1, -1], len(edge_weights)
        )
        self._d = (d0, d1)

    def d(self, k):
        """
        Return the CSR matrix of dₖ from degree k to degree k+1.

        k = 0: (d₀f)(i,j) = f(j) − f(i). Shape (2E, n).
        k = 1: (d₁α)(i,j,k) sums α(i,j) − α(j,i) cyclically.
        Shape (3T, 2E). Thus d₁d₀ = 0 by telescoping.
        """
        if k not in (0, 1):
            raise ValueError("The differential starts in degree 0 or 1")
        return self._d[k]

    def codifferential(self, k):
        """
        Return the CSR adjoint δₖ from degree k to k−1, for k = 1 or 2.

        With Wₖ = diag(weights[k]), δₖ = Wₖ₋₁⁻¹ dₖ₋₁ᵀ Wₖ.
        This makes ⟨dα, β⟩ₖ = ⟨α, δβ⟩ₖ₋₁ in the weighted inner products.
        """
        if k not in (1, 2):
            raise ValueError("The codifferential starts in degree 1 or 2")
        adjoint = self.d(k - 1).T.multiply(self.weights[k][None, :])
        return adjoint.multiply(1 / self.weights[k - 1][:, None]).tocsr()

    def laplacian(self, k):
        """
        Return the square CSR matrix Δₖ = dδ + δd on degree k.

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
        alpha = np.asarray(alpha)
        if alpha.shape[:1] != self.weights[1].shape:
            raise ValueError("Expected one value per directed edge")
        pairs = alpha.reshape(len(self.edges), 2, *alpha.shape[1:])
        reverse = pairs[:, ::-1].reshape(alpha.shape)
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
        tuple of three CSR matrices
            In degrees 0, 1 and 2, rows index source components and columns
            index target components. Each matrix reads the value at the
            image, e.g. (σ*α)(i,j) = α(σ(i),σ(j)). Collapsed edges and
            triangles give zero. Reversing a triangle changes its sign.
        """
        sigma = validate_indices(indices, len(self.weights[0]), len(target.weights[0]))
        functions = _incidence(sigma[:, None], [1], len(target.weights[0]))

        edge_index = {tuple(edge): j for j, edge in enumerate(target.directed_edges)}
        rows, columns = [], []
        for row, (i, j) in enumerate(sigma[self.directed_edges]):
            if i == j:
                continue
            if (i, j) not in edge_index:
                raise ValueError("A source edge maps to a missing target edge.")
            rows.append(row)
            columns.append(edge_index[i, j])
        edges = sparse.csr_matrix(
            (np.ones(len(rows)), (rows, columns)),
            shape=(len(self.weights[1]), len(target.weights[1])),
        )

        # The image of the base vertex picks one of three target readings.
        # Cyclic permutations keep the orientation. A reversal flips it.
        triangle_index = {tuple(face): j for j, face in enumerate(target.triangles)}
        rows, columns, signs = [], [], []
        for row, image in enumerate(sigma[self.triangles]):
            if len(set(image)) < 3:
                continue
            face = sorted(image)
            offset = 3 * triangle_index[tuple(face)]
            order = [face.index(vertex) for vertex in image]
            sign = 1 if (order[1] - order[0]) % 3 == 1 else -1
            for base in range(3):
                rows.append(3 * row + base)
                columns.append(offset + order[base])
                signs.append(sign)
        triangles = sparse.csr_matrix(
            (signs, (rows, columns)),
            shape=(len(self.weights[2]), len(target.weights[2])), dtype=float
        )
        return functions, edges, triangles

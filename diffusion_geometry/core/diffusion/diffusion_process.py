import numpy as np
from scipy.linalg import get_blas_funcs
from scipy.sparse import csr_matrix, diags, vstack
from scipy.sparse.linalg import LinearOperator, eigsh

from diffusion_geometry._array import (
    arange,
    asarray,
    index_sum,
    is_torch,
    namespace,
    ones,
    repeat,
    sparse_matrix,
    to_numpy,
)
from diffusion_geometry._blocks import map_blocks


def compute_local_bandwidths(nbr_distances: np.ndarray, k_bandwidth: int = 8):
    """
    Root mean square distance from each point to its first k_bandwidth neighbours.

    Parameters
    ----------
    nbr_distances : array
        Distances to neighbours in increasing order, starting with the point itself.
        Shape: [n, k]
    k_bandwidth : int
        Number of neighbours, including the point itself.

    Returns
    -------
    local_bandwidths : array
        Shape: [n]
    """
    bandwidths = namespace(nbr_distances).sqrt((nbr_distances[:, 1:k_bandwidth] ** 2).mean(1))
    if not (bandwidths > 0).all():
        raise ValueError(
            "The nearest neighbours of a point coincide with it. Remove repeated "
            "points, or choose a larger knn_bandwidth or a fixed_bandwidth."
        )
    return bandwidths


def tune_kernel(kernel_entries: np.ndarray, epsilons: np.ndarray):
    """
    Tunes the epsilon parameter for the kernel.

    Parameters
    ----------
    kernel_entries : array
        Precomputed kernel entries (dist² / bw).
        Shape: [n, k]
    epsilons : array
        Range of epsilon values to test.
        Shape: [e]

    Returns
    -------
    epsilon : float
        Optimal epsilon value.
    dim : float
        Estimated intrinsic dimension.
    """

    n, k = kernel_entries.shape
    xp = namespace(kernel_entries)

    def slopes(entries, grid):
        """Slope of log mean exp(-entries/ε) against log ε, between grid points."""

        def totals(rows):
            # Smaller terms vanish in the sum, and exp is many times slower if it underflows.
            return xp.exp((-entries[rows].reshape(1, -1) / grid[:, None]).clip(-80)).sum(1)

        means = sum(map_blocks(totals, n, k * len(grid), entries)) / (n * k)
        return xp.diff(xp.log(means)) / xp.diff(xp.log(grid))

    # The choice of interval is discrete, so differentiate only its two endpoints.
    fixed = kernel_entries.detach() if is_torch(kernel_entries) else kernel_entries
    start = int(slopes(fixed, epsilons).argmax())
    interval = epsilons[start : start + 2]
    return interval[0], 2 * slopes(kernel_entries, interval)[0]


def tuned_bandwidths(nbr_distances, nbr_indices, bandwidth_variability, knn_bandwidth):
    """
    Bandwidths proportional to a power of the density, with the scale that suits the data.

    Parameters
    ----------
    nbr_distances, nbr_indices : array
        Distances to neighbours and their indices.
        Shape: [n, k]
    bandwidth_variability : float
        Exponent β of the density q^β.
    knn_bandwidth : int
        Number of neighbours that set the length scale of the density estimate.

    Returns
    -------
    bandwidths : array
        Shape: [n]
    epsilon : float
        Scale of the kernel exp(-dist² / (ε bw(x) bw(y))).
    dim : float
        Estimated intrinsic dimension.
    """
    xp = namespace(nbr_distances)
    n = len(nbr_distances)
    epsilons = 2.0 ** asarray(np.arange(-10, 10, 0.25), nbr_distances)

    # Estimate the density q with a kernel as wide as the local spacing of the points.
    spacing = compute_local_bandwidths(nbr_distances, knn_bandwidth)
    entries = nbr_distances**2 / (spacing[nbr_indices] * spacing[:, None])
    epsilon, dim = tune_kernel(entries, epsilons)
    kernel = xp.exp(-entries / epsilon) / (np.pi * epsilon) ** (dim / 2)
    density = kernel.sum(1) / (n * spacing**dim)

    # Give q^β the length scale of the data, so that ε has no units and its grid
    # suits any density of points.
    bandwidths = density**bandwidth_variability
    bandwidths = bandwidths * (xp.quantile(spacing, 0.5) / xp.quantile(bandwidths, 0.5))
    entries = nbr_distances**2 / (bandwidths[nbr_indices] * bandwidths[:, None])
    return bandwidths, *tune_kernel(entries, epsilons)


def markov_chain(
    nbr_distances,
    nbr_indices,
    c=0,
    bandwidth_variability=-0.5,
    knn_bandwidth=8,
    fixed_bandwidth=None,
):
    """
    Computes the diffusion kernel P by normalising a Gaussian kernel twice.

    K(x, y) = exp(-dist² / (ε bw(x) bw(y))) has density estimate q(x) = ∑ K(x, y) / bw(x)^dim.
    Then P(x, y) is K(x, y) / (q(x) q(y))^α, divided by its row sums.

    Parameters
    ----------
    nbr_distances : array
        Distances to neighbors.
        Shape: [n, k]
    nbr_indices : array
        Indices of neighbors.
        Shape: [n, k]
    c : float
        Parameter in the estimated weighted Laplacian Δ(f) + c ∇(f) ⋅ ∇(q)/q.
    bandwidth_variability : float
        Exponent β of the variable bandwidth q^β.
    knn_bandwidth : int
        Number of neighbours that set the length scale of the density estimate.
    fixed_bandwidth : float, optional
        Length scale h of the kernel exp(-dist² / h²), in place of a variable
        bandwidth. This is the case bw = 1, ε = h² and β = 0.

    Returns
    -------
    diffusion_kernel : array
        Row-stochastic diffusion kernel matrix.
        Shape: [n, k]
    bandwidths : array
        Local bandwidths ρ = ε bw² / 4 of the diffusion.
        Shape: [n]
    """
    xp = namespace(nbr_distances)
    if fixed_bandwidth is None:
        widths, epsilon, dim = tuned_bandwidths(
            nbr_distances, nbr_indices, bandwidth_variability, knn_bandwidth
        )
        alpha = 1 - c / 2 + bandwidth_variability * (dim / 2 + 1)
    else:
        if not 0 < fixed_bandwidth < np.inf:
            raise ValueError("fixed_bandwidth must be a positive finite scalar")
        widths, epsilon, dim = ones(len(nbr_distances), nbr_distances), fixed_bandwidth**2, 0
        alpha = 1 - c / 2

    kernel = xp.exp(-(nbr_distances**2) / (epsilon * widths[nbr_indices] * widths[:, None]))
    density = kernel.sum(1) / widths**dim
    weights = density**-alpha
    kernel = kernel * (weights[:, None] * weights[nbr_indices])
    return kernel / kernel.sum(1)[:, None], epsilon * widths**2 / 4


def build_symmetric_kernel_matrix(diffusion_kernel, nbr_indices):
    """
    Constructs a symmetric sparse kernel matrix from the row-stochastic diffusion kernel.

    Parameters
    ----------
    diffusion_kernel : array
        Row-stochastic diffusion kernel matrix.
        Shape: [n, k]
    nbr_indices : array
        Indices of neighbors.
        Shape: [n, k]

    Returns
    -------
    K : sparse matrix
        Symmetric kernel matrix, in SciPy unless it carries gradients.
        Shape: [n, n]
    row_sums : array
        Row sums of the symmetric matrix.
        Shape: [n]
    """

    n, k = diffusion_kernel.shape
    P, j = diffusion_kernel.reshape(-1), nbr_indices.reshape(-1)
    xp = namespace(P)

    def symmetric_rows(rows):
        """These rows of K, from the steps that leave them and those that arrive."""
        size = rows.stop - rows.start
        arriving = ((j >= rows.start) & (j < rows.stop)).nonzero()[:, 0]
        i = xp.concatenate((repeat(arange(size, like=j), k), j[arriving] - rows.start))
        columns = xp.concatenate((nbr_indices[rows].reshape(-1), arriving // k))
        values = xp.concatenate((diffusion_kernel[rows].reshape(-1), P[arriving])) / 2
        part = sparse_matrix(i, columns, values, (size, n)).to_sparse_csr()
        arrays = part.values(), part.col_indices().int(), part.crow_indices()
        return csr_matrix(tuple(map(to_numpy, arrays)), (size, n))

    if is_torch(P) and P.requires_grad:
        # Each step i → j contributes P[i, j] / 2 to both (i, j) and (j, i).
        i = repeat(arange(n, like=j), k)
        K = sparse_matrix(xp.concatenate((i, j)), xp.concatenate((j, i)),
                          xp.concatenate((P, P)) / 2, (n, n))
    elif is_torch(P) and P.is_cuda:
        # A GPU sorts the entries far faster than SciPy, but needs a lot of memory for it.
        K = vstack(list(map_blocks(symmetric_rows, n, 16 * k, P, limit=1024**3)), "csr")
    else:
        half = csr_matrix((to_numpy(P) / 2, to_numpy(j), np.arange(0, n * k + 1, k)), (n, n))
        K = csr_matrix(half + half.T)
    return K, kernel_degrees(diffusion_kernel, nbr_indices)


def kernel_degrees(diffusion_kernel, nbr_indices):
    """Row sums of K = (P + Pᵀ)/2, without forming K."""
    incoming = index_sum(diffusion_kernel.reshape(-1), nbr_indices.reshape(-1), len(nbr_indices))
    return (diffusion_kernel.sum(1) + incoming) / 2


def _kernel_eigenvectors(kernel, degrees, count):
    """
    The first eigenvectors of D⁻¹ᐟ² K D⁻¹ᐟ², from the largest eigenvalue down.

    Lanczos iteration can miss copies of a repeated eigenvalue, such as the 1 that
    each separate cluster contributes. So we look for a larger eigenvalue than those
    we kept, orthogonal to every vector found so far, until there is none.
    """
    n = len(degrees)
    scale = diags(degrees**-0.5)
    matrix = csr_matrix(scale @ kernel @ scale)
    if n < max(1000, 3 * count):
        # A small matrix is quick to diagonalise exactly.
        return np.linalg.eigh(matrix.toarray())[1][:, : -count - 1 : -1]

    # Converge fully from fixed starts, so the same data gives the same basis.
    rng = np.random.default_rng(0)
    values, vectors = eigsh(matrix, count, which="LA", v0=rng.standard_normal(n))

    def remaining(v):
        # Eigenvalues lie in [-1, 1], so this moves those we found below the others.
        # Like eigsh, use SciPy's BLAS. NumPy's threads would compete with it for the CPUs.
        gemv = get_blas_funcs("gemv", (vectors,))
        return matrix @ v - gemv(2, vectors, gemv(1, vectors, v, trans=1))

    operator = LinearOperator((n, n), remaining, dtype=matrix.dtype)
    tol = np.finfo(matrix.dtype).eps ** 0.5
    while True:
        value, vector = eigsh(operator, 1, which="LA", v0=rng.standard_normal(n), tol=tol)
        if value[0] <= np.sort(values)[-count] + tol:
            return vectors[:, np.argsort(values)[: -count - 1 : -1]]
        values, vectors = np.append(values, value), np.hstack((vectors, vector))


def compute_eigenfunction_basis(
    symmetric_kernel_matrix,
    row_sums,
    n0=40,
):
    """
    Computes the functional basis {φ_i} for the diffusion geometry.

    Here we use the Diffusion Maps eigenfunctions as our choice of basis,
    but the geometry can support other function bases.

    Parameters
    ----------
    symmetric_kernel_matrix : sparse matrix
        Symmetric kernel matrix K.
        Shape: [n, n]
    row_sums : array
        Row sums of K, representing the unnormalised measure μ.
        Shape: [n]
    n0 : int
        Number of coefficient functions to compute.

    Returns
    -------
    u : array
        The basis of coefficient functions {φ_i}.
        Shape: [n, n0]
        Ordered by increasing diffusion energy. On a connected graph
        the first function is constant, up to solver tolerance.
    """

    n = len(row_sums)
    count = min(max(1, int(n0)), n)
    if not (row_sums > 0).all():
        raise ValueError("Every row of the kernel needs a positive sum.")
    if is_torch(row_sums):
        from .eigenvectors import kernel_eigenvectors
    else:
        kernel_eigenvectors = _kernel_eigenvectors
    # Low energy 1 - λ means an eigenvalue λ near 1.
    vectors = kernel_eigenvectors(symmetric_kernel_matrix, row_sums, count)

    # Normalise so the basis is orthonormal for the probability measure
    # μ = row_sums / Σ row_sums. Then φ_0 = 1 on a connected graph. The sign of
    # an eigenfunction is arbitrary, so make each one positive at the first point.
    xp = namespace(row_sums)
    basis = xp.sqrt(row_sums.sum() / row_sums)[:, None] * vectors
    return basis * xp.where(basis[0] < 0, -1, 1)

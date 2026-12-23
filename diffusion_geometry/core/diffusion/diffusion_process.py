import numpy as np
from scipy.sparse import diags, issparse
from scipy.sparse.linalg import eigsh

from diffusion_geometry._array import (
    arange,
    asarray,
    index_sum,
    is_torch,
    map_blocks,
    namespace,
    ones,
    repeat,
    sparse_matrix,
)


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
            return xp.exp(-entries[rows].reshape(1, -1) / grid[:, None]).sum(1)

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
        Symmetric kernel matrix.
        Shape: [n, n]
    row_sums : array
        Row sums of the symmetric matrix.
        Shape: [n]
    """

    n, k = diffusion_kernel.shape
    i, j = repeat(arange(n, like=nbr_indices), k), nbr_indices.reshape(-1)
    # Each step i → j contributes P[i, j] / 2 to both (i, j) and (j, i).
    xp, half = namespace(diffusion_kernel), diffusion_kernel.reshape(-1) / 2
    K = sparse_matrix(xp.concatenate((i, j)), xp.concatenate((j, i)),
                      xp.concatenate((half, half)), (n, n))
    return K, kernel_degrees(diffusion_kernel, nbr_indices)


def kernel_degrees(diffusion_kernel, nbr_indices):
    """Row sums of K = (P + Pᵀ)/2, without forming K."""
    incoming = index_sum(diffusion_kernel.reshape(-1), nbr_indices.reshape(-1), len(nbr_indices))
    return (diffusion_kernel.sum(1) + incoming) / 2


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
    if is_torch(row_sums):
        from .eigenvectors import kernel_eigenvectors

        vectors = kernel_eigenvectors(symmetric_kernel_matrix, row_sums, count)
    else:
        scale = diags(row_sums**-0.5)
        normalised = scale @ symmetric_kernel_matrix @ scale
        # Low energy means eigenvalue λ near 1, so take the largest algebraic
        # eigenvalues (not the largest |λ|, which can be near -1) and reverse
        # them into increasing energy 1 - λ.
        if count < n:
            # Converge fully from a fixed start, so the same data gives the same basis.
            start = np.random.default_rng(0).standard_normal(n)
            _, vectors = eigsh(normalised, count, which="LA", v0=start)
        else:
            _, vectors = np.linalg.eigh(normalised.toarray() if issparse(normalised) else normalised)
        vectors = vectors[:, ::-1]

    # Normalise so the basis is orthonormal for the probability measure
    # μ = row_sums / Σ row_sums. Then φ_0 = 1 on a connected graph. The sign of
    # an eigenfunction is arbitrary, so make each one positive at the first point.
    xp = namespace(row_sums)
    basis = xp.sqrt(row_sums.sum() / row_sums)[:, None] * vectors
    return basis * xp.where(basis[0] < 0, -1, 1)

import numpy as np
from scipy.sparse import csr_matrix, diags, issparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.spatial import KDTree
from sklearn.neighbors import NearestNeighbors

from diffusion_geometry._array import (
    arange,
    blas_threads,
    index_sum,
    is_torch,
    map_blocks,
    namespace,
    repeat,
    sparse_matrix,
)


def knn_graph(data_matrix: np.ndarray, knn_kernel: int = 32, *, block_size=None, backend="native"):
    """
    Computes k-nearest neighbor graph.

    Parameters
    ----------
    data_matrix : array
        Input data coordinates.
        Shape: [n, d]
    knn_kernel : int
        Number of nearest neighbors for the graph.
    block_size : int, optional
        Query rows per block when comparing all pairs of points on the GPU.
    backend : {"native", "keops"}
        Use the default search for the input array or opt into PyKeOps
        for torch tensors.

    Returns
    -------
    nbr_distances : array
        Distances to neighbors.
        Shape: [n, k]
    nbr_indices : array
        Indices of neighbors.
        Shape: [n, k]
    """
    if is_torch(data_matrix):
        from .torch_ops import neighbours

        k = min(knn_kernel, len(data_matrix))
        return neighbours(data_matrix, k, block_size, backend=backend)
    if backend != "native":
        raise ValueError("NumPy inputs require knn_backend='native'")
    return cpu_neighbours(np.asarray(data_matrix), knn_kernel)


def cpu_neighbours(x, k):
    """
    Distances and indices of the k nearest points to each row of x.

    A tree rules out most pairs of points in low dimension. In higher dimensions
    it has to visit nearly all of them, and comparing all pairs with matrix
    products is up to 30 times faster.
    """
    if k > len(x):
        raise ValueError("Expected at least as many points as neighbours.")
    if x.shape[1] <= 8:
        return KDTree(x).query(x, np.arange(1, k + 1), workers=blas_threads())
    # Matrix products lose digits to rounding when the points are far from the origin.
    x = x - x.mean(0)
    return NearestNeighbors(n_neighbors=k, algorithm="brute").fit(x).kneighbors(x)


def compute_local_bandwidths(
    nbr_distances: np.ndarray, k_bandwidth: int = 8, bandwidth_type: str = "l2"
):
    """
    Computes local bandwidths from neighbor distances.

    Parameters
    ----------
    nbr_distances : array
        Distances to neighbors.
        Shape: [n, k]
    k_bandwidth : int
        Number of neighbors to use for bandwidth estimation.
    bandwidth_type : str
        Method for bandwidth estimation ('k', 'l1', 'l2').

    Returns
    -------
    local_bandwidths : array
        Estimated local bandwidths.
        Shape: [n]
    """

    if bandwidth_type == "k":
        # Use the distance to the k_bandwidth-th neighbor
        local_bandwidths = nbr_distances[:, k_bandwidth]
    elif bandwidth_type == "l1":
        # Mean distance to the first k_bandwidth neighbors
        local_bandwidths = nbr_distances[:, 1:k_bandwidth].mean(axis=1)
    elif bandwidth_type == "l2":
        # Root mean square distance to the first k_bandwidth neighbors
        local_bandwidths = namespace(nbr_distances).sqrt(
            (nbr_distances[:, 1:k_bandwidth] ** 2).mean(axis=1))
    else:
        raise ValueError(f"Unknown bandwidth_type: {bandwidth_type}")

    return local_bandwidths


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


def markov_chain(
    nbr_distances,
    nbr_indices,
    c=0,
    bandwidth_variability=-0.5,
    knn_bandwidth=8,
    fixed_bandwidth=None,
):
    """
    Computes the diffusion kernel using a specific Markov chain construction.
    K_α(x, y) = k(x, y) / (q(x)^α q(y)^α)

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
        Variable bandwidth exponent q^bandwidth_variability.
        0 for fixed (standard Gaussian), -0.5 for variable (Diffusion Maps).
    knn_bandwidth : int
        Number of NNs for bandwidth estimation.
    fixed_bandwidth : float, optional
        Explicit Gaussian length scale. When provided, automatic bandwidth
        estimation and tuning are skipped.

    Returns
    -------
    diffusion_kernel : array
        Row-stochastic diffusion kernel matrix.
        Shape: [n, k]
    bandwidths : array
        Estimated local bandwidths ρ used for the kernel.
        Shape: [n]
    """

    xp = namespace(nbr_distances)
    n, knn_kernel = nbr_distances.shape
    assert nbr_indices.shape == (n, knn_kernel)

    if fixed_bandwidth is not None:
        if is_torch(fixed_bandwidth):
            valid = fixed_bandwidth.ndim == 0 and xp.isfinite(fixed_bandwidth)
        else:
            try:
                fixed_bandwidth = float(fixed_bandwidth)
            except (TypeError, ValueError) as exc:
                raise ValueError("fixed_bandwidth must be a positive finite scalar") from exc
            valid = np.isfinite(fixed_bandwidth)
        if not valid or fixed_bandwidth <= 0:
            raise ValueError("fixed_bandwidth must be a positive finite scalar")

        kernel = xp.exp(-(nbr_distances**2) / fixed_bandwidth**2)
        density_estimate = kernel.sum(axis=1)
        alpha = 1 - c / 2
        density_estimate_alpha = density_estimate**(-alpha)
        kernel_alpha = kernel * (
            density_estimate_alpha[:, None]
            * density_estimate_alpha[nbr_indices]
        )
        row_sums = kernel_alpha.sum(axis=1)
        diffusion_kernel = kernel_alpha / row_sums[:, None]
        bandwidths = xp.ones_like(row_sums) * (fixed_bandwidth**2 / 4)

        return diffusion_kernel, bandwidths

    # 1. Compute the kernel bandwidths rho via kernel density estimation.

    # Define and tune bandwidths for the density estimation kernel.
    bandwidths_A = compute_local_bandwidths(
        nbr_distances, knn_bandwidth, "l2")  # [n]
    kernel_entries_A = nbr_distances**2 / (
        bandwidths_A[nbr_indices] * bandwidths_A[:, None]
    )
    if is_torch(nbr_distances):
        dtype, device = nbr_distances.dtype, nbr_distances.device
        epsilons = 2 ** xp.arange(-10., 10., .25, device=device, dtype=dtype)
    else:
        epsilons = 2 ** np.arange(-10, 10, 0.25)
    epsilon_A, dim_A = tune_kernel(kernel_entries_A, epsilons)

    # Compute the kernel density estimate q0 for q.
    kernel_A = xp.exp(-kernel_entries_A / epsilon_A) / (
        (np.pi * epsilon_A) ** (dim_A / 2)
    )  # [n, knn_kernel]
    density_estimate_A = kernel_A.sum(
        axis=1) / (n * bandwidths_A**dim_A)  # [n]

    # Define and tune the bandwidths bw with density_estimate_A.
    bandwidths_B = density_estimate_A**bandwidth_variability  # [n]
    # Give them the length scale of the data, so that ε has no units and its grid
    # suits any density of points.
    bandwidths_B = bandwidths_B * (xp.quantile(bandwidths_A, .5) / xp.quantile(bandwidths_B, .5))
    kernel_entries_B = nbr_distances**2 / (
        bandwidths_B[nbr_indices] * bandwidths_B[:, None]
    )  # [n, knn_kernel]
    epsilon_B, dim_B = tune_kernel(kernel_entries_B, epsilons)

    # 2. Compute the kernel K using the bandwidths bw.

    # Compute K, and an improved kernel density estimate q1.
    kernel_B = xp.exp(-kernel_entries_B / epsilon_B)  # [n, knn_kernel]
    density_estimate_B = kernel_B.sum(axis=1) / (bandwidths_B**dim_B)  # [n]

    # Normalise K with the 'alpha' normalisation, in terms of bandwidth_variability and c.
    alpha = 1 - c / 2 + bandwidth_variability * (dim_B / 2 + 1)
    density_estimate_alpha = density_estimate_B ** (-alpha)  # [n]
    kernel_alpha = kernel_B * (
        density_estimate_alpha[:, None] * density_estimate_alpha[nbr_indices]
    )  # [n, k]

    # 3. Compute the Markov chain from K.
    row_sums = kernel_alpha.sum(axis=1)  # [n]
    diffusion_kernel = kernel_alpha / row_sums[:, None]  # [n, k]

    # 4. Compute the bandwidths.
    bandwidths = (epsilon_B * bandwidths_B**2) / 4  # [n]

    return diffusion_kernel, bandwidths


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

    # Compute eigenfunctions of K via symmetric normalisation.
    if is_torch(symmetric_kernel_matrix):
        from .torch_ops import eigenfunctions

        return eigenfunctions(symmetric_kernel_matrix, row_sums, n0)
    sym_normalisation = diags(row_sums ** (-1 / 2))
    K_sym = sym_normalisation @ symmetric_kernel_matrix @ sym_normalisation
    n = K_sym.shape[0]
    n0_eff = int(min(max(1, n0), n))

    # Low energy means eigenvalue λ near 1, so take the largest algebraic
    # eigenvalues (not the largest |λ|, which can be near -1) and reverse
    # them into increasing energy 1 - λ.
    # Iterating only pays when a small share of the modes is wanted.
    if 10 * n0_eff <= n:
        # Converge fully from a fixed start, so the same data gives the same
        # basis. A random start with a loose tolerance moved low Hodge
        # eigenvalues by tens of percent between runs.
        start = np.random.default_rng(0).standard_normal(n)
        # The solver can miss copies of a repeated eigenvalue. Each component of
        # the graph has a mode with λ = 1, so write these down and move them to -1.
        # Links below rounding error do not connect anything.
        links = K_sym > np.finfo(K_sym.dtype).eps
        count, component = connected_components(links, directed=False)
        masses = np.bincount(component, row_sums)
        # Each row has one entry, so a sparse matrix holds the modes in O(n) memory.
        known = csr_matrix(
            (np.sqrt(row_sums / masses[component]), (np.arange(n), component)), (n, count)
        )
        others = LinearOperator(
            (n, n), lambda x: K_sym @ x - 2 * known @ (known.T @ x), dtype=K_sym.dtype
        )
        vectors = known[:, :n0_eff].toarray()[:, ::-1]
        if count < n0_eff:
            _, rest = eigsh(others, n0_eff - count, which="LA", v0=start)
            vectors = np.hstack((rest, vectors))
    else:
        _, vectors = np.linalg.eigh(K_sym.toarray() if issparse(K_sym) else K_sym)
        vectors = vectors[:, -n0_eff:]

    # Normalise so the basis is orthonormal for the probability measure
    # μ = row_sums / Σ row_sums. Then φ_0 = 1 on a connected graph.
    basis = (sym_normalisation @ vectors[:, ::-1]) * np.sqrt(row_sums.sum())
    if basis[:, 0].sum() < 0:
        basis[:, 0] *= -1
    return basis

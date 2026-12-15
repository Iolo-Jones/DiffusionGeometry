from opt_einsum import contract
# from .basis_utils import get_wedge_basis_indices, get_symmetric_basis_indices
import numpy as np
from numpy.linalg import det
from scipy import sparse

from diffusion_geometry.utils.basis_utils import get_symmetric_basis_indices, get_wedge_basis_indices


def carre_du_champ_knn(
    f, h, diffusion_kernel, nbr_indices, bandwidths=None, use_mean_centres=True
):
    """
    General carré du champ computation between two arbitrary functions.

    Γ_p(f, h) = (1/2ρ) * Cov_p(f, h)

    If use_mean_centres=True, then
    Cov_p(f, h) = E_p[(f - E_p[f])(h - E_p[h])]
    in the local neighbourhood of each point p.

    If use_mean_centres=False, then
    Cov_p(f, h) = E_p[(f - f(p))(h - h(p))]
    is centred at the point itself.

    Parameters
    ----------
    f, h : array
        Functions with arbitrary trailing dimensions.
        Shape: [n, ...]
    diffusion_kernel : array
        Diffusion kernel matrix (rows sum to 1).
        Shape: [n, k]
    nbr_indices : array
        Indices for the k nearest neighbours.
        Shape: [n, k]
    bandwidths : array, optional
        Local bandwidths ρ.
        Shape: [n]
    use_mean_centres : bool
        Whether to use local means as centres for covariance.

    Returns
    -------
    cdc : array
        carré du champ (covariance) field.
        Shape: [n, f_shape, h_shape]
    """
    # Note: this implementation uses the 'expectation of differences' implementation
    # rather than computing E(fh) - E(f)E(h). This avoids catastrophic cancellation.
    # If f_shape, h_shape < k the expanded version is marginally better in compute time
    # and memory, but for f_shape, h_shape >> k (the important case) this 'differences'
    # implementation is much more memory efficient.

    n, k = diffusion_kernel.shape
    f_shape = f.shape[1:]
    h_shape = h.shape[1:]

    # Flatten f and h to 2D
    f_flat = f.reshape(n, -1)  # [n, f_flat]
    h_flat = h.reshape(n, -1)  # [n, h_flat]

    # Get neighbour values
    nbrs_f = f_flat[nbr_indices]  # [n, k, f_flat]
    nbrs_h = h_flat[nbr_indices]  # [n, k, h_flat]

    if use_mean_centres:
        # Compute local means E_i[f] and E_j[h]
        means_f = (diffusion_kernel[:, :, None] *
                   nbrs_f).sum(axis=1)  # [n, f_flat]
        means_h = (diffusion_kernel[:, :, None] *
                   nbrs_h).sum(axis=1)  # [n, h_flat]
        # Differences (f_i - E_i[f]) and (h_j - E_j[h])
        diff_f = nbrs_f - means_f[:, None, :]  # [n, k, f_flat]
        diff_h = nbrs_h - means_h[:, None, :]  # [n, k, h_flat]
    else:
        # Differences (f_i - f_i) and (h_j - h_j)
        diff_f = nbrs_f - f_flat[:, None, :]  # [n, k, f_flat]
        diff_h = nbrs_h - h_flat[:, None, :]  # [n, k, h_flat]

    # Covariance Cov(f_i, h_j): [n, f_flat, h_flat]
    # Shape: (n, k, f_flat), (n, k, h_flat), (n, k) -> (n, f_flat, h_flat)
    # Formula: E_p[(f - E_p[f])(h - E_p[h])] = ∑_k w_{pk} (f_k - \bar{f}_p)(h_k - \bar{h}_p)
    cdc_flat = contract("pki,pkj,pk->pij", diff_f, diff_h, diffusion_kernel)
    if bandwidths is None:
        cdc_flat /= 2
    else:
        cdc_flat /= 2 * bandwidths[:, None, None]

    # Reshape result to [n, (f_shape), (h_shape)]
    result_shape = (n,) + f_shape + h_shape
    return cdc_flat.reshape(result_shape)


def carre_du_champ_graph(
    f, h, diffusion_kernel, edge_index, bandwidths=None, use_mean_centres=True,
    *, block_bytes=1024**2,
):
    """
    Pair changes of two functions on a graph given as a list of edges.

    If the walk starts at i and visits j with probability P[i, j], then

        Γᵢ(f, h) = Σⱼ P[i, j] (f(j) − cᵢ(f)) (h(j) − cᵢ(h)) / (2ρᵢ).

    Parameters
    ----------
    f, h : arrays, shapes (n, *F) and (n, *H)
        Measurements on the n vertices. Trailing axes index components.
    diffusion_kernel : array, shape (num_edges,)
        Probabilities P[i, j], summing to one for each starting vertex i.
    edge_index : array, shape (2, num_edges)
        Each column is (j, i). The neighbour j contributes to the sum at i.
    bandwidths : array, shape (n,), optional
        Positive time scale ρᵢ at each vertex, defaulting to one.
    use_mean_centres : bool, default True
        Centre on the mean cᵢ(f) = Pf(i) for covariance between destinations.
        Set to False for changes from the starting value cᵢ(f) = f(i).

    block_bytes : int or None, optional
        Budget for temporary outer products, in bytes (default 1 MiB).
        Process at least one edge at a time. None processes all edges at once.

    Returns
    -------
    ndarray, shape (n, *F, *H)
        Pairing of every component of f with every component of h.
    """
    neighbours, vertices = edge_index
    n = len(f)
    dtype = np.result_type(f.dtype, h.dtype, np.asarray(diffusion_kernel).dtype, np.float32)
    # Group steps by starting vertex, summing probabilities of parallel edges.
    transition = sparse.csr_matrix(
        (np.asarray(diffusion_kernel, dtype=dtype), (vertices, neighbours)), shape=(n, n)
    )
    return _graph_pairing(f, h, transition, np.arange(n), bandwidths,
                          use_mean_centres, block_bytes)


def _graph_pairing(f, h, transition, rows, bandwidths, use_mean_centres, block_bytes):
    """Row r of transition describes a step from vertex rows[r]."""
    dtype = np.result_type(f.dtype, h.dtype, transition.dtype, np.float32)
    x = f.reshape(len(f), int(np.prod(f.shape[1:])))
    y = h.reshape(len(h), int(np.prod(h.shape[1:])))
    centre_f = transition @ x if use_mean_centres else x[rows]
    centre_h = transition @ y if use_mean_centres else y[rows]
    pairing = np.zeros((len(rows), x.shape[1], y.shape[1]), dtype=dtype)

    # A single vectorised pass can require E × dim(f) × dim(h) entries.
    # Split only the edge axis, keeping each block in CSR order.
    size = max(1, transition.nnz)
    if block_bytes is not None:
        if not isinstance(block_bytes, (int, np.integer)) or block_bytes <= 0:
            raise ValueError("block_bytes must be a positive integer or None")
        product_bytes = dtype.itemsize * x.shape[1] * y.shape[1]
        size = max(1, int(block_bytes) // max(1, product_bytes))

    starts = np.repeat(np.arange(len(rows)), np.diff(transition.indptr))
    for start in range(0, transition.nnz, size):
        edges = slice(start, start + size)
        i, j = starts[edges], transition.indices[edges]
        # Subtract before multiplying to avoid cancellation. Promote unsigned
        # values before subtraction so downward steps have negative increments.
        df = np.subtract(x[j], centre_f[i], dtype=dtype)
        dh = np.subtract(y[j], centre_h[i], dtype=dtype)
        df *= transition.data[edges, None]
        products = df[:, :, None] * dh[:, None, :]

        # Sum contiguous runs of equal starting vertices. A row can span blocks.
        offsets = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
        pairing[i[offsets]] += np.add.reduceat(products, offsets, axis=0)
        del products

    pairing /= 2 if bandwidths is None else 2 * np.asarray(bandwidths)[:, None, None]
    return pairing.reshape((len(rows),) + f.shape[1:] + h.shape[1:])


def gamma_compound(gamma_coords, k):
    """
    Compute the k-th compound matrix submatrices and their determinants for each point.

    Parameters
    ----------
    gamma_coords : array
        Coordinate carré du champ matrices at each point Γ(x_i, x_j).
        Shape: [n, d, d]
    k : int
        Form degree.

    Returns
    -------
    submatrices : array
        k×k submatrices for each point and combination pair.
        Shape: [n, Ck, Ck, k, k] where Ck = comb(d, k)
    dets : array
        k-th compound matrix determinant for each point det(Γ(x_J, x_{J'})).
        Shape: [n, Ck, Ck]
        Entry [p, a, b] is det(Γ[p][J_a, J_b]) where J_a, J_b are
        k-combinations of {0,...,d-1} in lex order.
    """
    n, d, _ = gamma_coords.shape

    if k == 0:
        # Convention: 0th compound = 1
        submatrices = np.empty((n, 1, 1, 0, 0))  # empty 0×0 matrices
        dets = np.ones((n, 1, 1), dtype=gamma_coords.dtype)
        return submatrices, dets

    if k == 1:
        # 1st compound is just the original matrix
        submatrices = gamma_coords[:, :, :, None, None]  # (n, d, d, 1, 1)
        dets = gamma_coords  # (n, d, d)
        return submatrices, dets

    if k == d:
        # dth compound = determinant of the whole matrix
        submatrices = gamma_coords[:, None, None, :, :]  # (n, 1, 1, d, d)
        dets = np.linalg.det(gamma_coords).reshape(n, 1, 1)
        return submatrices, dets

    idx = get_wedge_basis_indices(d, k)  # (Ck, k)
    Ck = idx.shape[0]

    # Slice out [n, Ck, Ck] lots of k×k submatrices
    rows_taken = np.take(gamma_coords, idx, axis=1)  # (n, Ck, k, d)
    cols_taken = np.take(rows_taken, idx, axis=3)  # (n, Ck, k, Ck, k)
    submatrices = np.moveaxis(cols_taken, 2, -2)  # (n, Ck, Ck, k, k)

    dets = det(submatrices.reshape(-1, k, k))  # (n*Ck*Ck,)
    dets = dets.reshape(n, Ck, Ck)

    return submatrices, dets


def gamma_02(gamma_coords):
    """
    Create expanded carré du champ tensor for full (0,2)-tensors.

    This creates the tensor used in g^{(0,2)} computations, representing all
    pairwise combinations of coordinate indices.

    Γ_{0,2}(dx_j ⊗ dx_J, dx_k ⊗ dx_K) = Γ(x_j, x_k) Γ(x_J, x_{K})

    Parameters
    ----------
    gamma_coords : array
        Coordinate carré du champ matrices at each point Γ(x_i, x_j).
        Shape: [n, d, d]

    Returns
    -------
    gamma_02 : array
        Expanded Γ matrix where gamma_02[p, j ⊗ k, J ⊗ K] =
        Γ(x_j, x_J) Γ(x_k, x_K) with indices flattened.
        Shape: [n, d*d, d*d]
    """
    n, d, _ = gamma_coords.shape

    # Γ_p(x_j, x_J) Γ_p(x_k, x_K)
    # Shape: (n, d, d), (n, d, d) -> (n, d, d, d, d)
    # p: point index, j, J, k, K: coordinate indices
    expanded = contract("pjJ,pkK->pjkJK", gamma_coords, gamma_coords)

    # Reshape to (n, d^2, d^2) format
    expanded = expanded.reshape(n, d * d, d * d)

    return expanded


def gamma_02_sym(gamma_coords):
    """
    Compute the symmetric part of the coordinate carré du champ matrix with proper
    weighting for off-diagonal elements in the inner product.

    For symmetric tensors, off-diagonal basis elements should contribute
    twice as much to the inner product to account for both (i,j) and (j,i)
    positions in the full tensor.

    Parameters
    ----------
    gamma_coords : array
        Coordinate carré du champ matrices at each point Γ(x_i, x_j).
        Shape: [n, d, d]

    Returns
    -------
    sym_gamma : array
        Symmetric Γ matrix with proper off-diagonal weighting.
        Shape: [n, d_sym, d_sym] where d_sym = d * (d + 1) / 2
    """
    d = gamma_coords.shape[1]
    sym_idx = get_symmetric_basis_indices(d)

    j1 = sym_idx[:, 0]
    j2 = sym_idx[:, 1]

    gamma_j1k1 = gamma_coords[:, j1, :][:, :, j1]
    gamma_j2k2 = gamma_coords[:, j2, :][:, :, j2]
    gamma_j1k2 = gamma_coords[:, j1, :][:, :, j2]
    gamma_j2k1 = gamma_coords[:, j2, :][:, :, j1]

    sym_gamma = 0.5 * (gamma_j1k1 * gamma_j2k2 + gamma_j1k2 * gamma_j2k1)

    # Apply weighting factors for off-diagonal elements
    # Create masks for diagonal vs off-diagonal basis elements
    is_diag_row = j1 == j2
    # Same as is_diag_row, for clarity
    is_diag_col = sym_idx[:, 0] == sym_idx[:, 1]

    # Weight matrix: 1 for diagonal-diagonal, 2 for diagonal-off-diagonal or off-diagonal-diagonal,
    # 4 for off-diagonal-off-diagonal
    weight_matrix = np.ones((len(sym_idx), len(sym_idx)))
    weight_matrix[~is_diag_row, :] *= 2  # Off-diagonal rows get factor 2
    weight_matrix[:, ~is_diag_col] *= 2  # Off-diagonal columns get factor 2

    # Apply weights
    sym_gamma = sym_gamma * weight_matrix[None, :, :]

    return sym_gamma

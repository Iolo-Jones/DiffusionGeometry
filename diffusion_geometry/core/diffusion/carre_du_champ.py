# from .basis_utils import get_wedge_basis_indices, get_symmetric_basis_indices
import numpy as np
from opt_einsum import contract
from scipy import sparse

from diffusion_geometry._array import (
    concatenate,
    index_sum,
    indices,
    is_torch,
    namespace,
    row_blocks,
)
from diffusion_geometry.utils.basis_utils import (
    get_symmetric_basis_indices,
    get_wedge_basis_indices,
)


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
    # Differences are formed before multiplying, rather than E(fh) - E(f)E(h),
    # to avoid catastrophic cancellation.
    n, k = diffusion_kernel.shape
    f_flat = f.reshape(n, -1)  # [n, f_flat]
    h_flat = h.reshape(n, -1)  # [n, h_flat]

    def covariance(rows):
        weights, nbrs = diffusion_kernel[rows], nbr_indices[rows]
        diff_f = _increments(f_flat, weights, nbrs, rows, use_mean_centres)
        diff_h = diff_f if f is h else _increments(h_flat, weights, nbrs, rows, use_mean_centres)
        # ∑_k w_{pk} (f_k - \bar{f}_p)(h_k - \bar{h}_p), as one matrix product per point.
        cov = diff_f.swapaxes(1, 2) @ (weights[:, :, None] * diff_h)
        return cov / (2 if bandwidths is None else 2 * bandwidths[rows, None, None])

    # Only one block of points holds its neighbours' values at a time.
    width = k * (f_flat.shape[1] + h_flat.shape[1])
    cdc_flat = concatenate([covariance(rows) for rows in row_blocks(n, width, diffusion_kernel)])
    return cdc_flat.reshape((n,) + f.shape[1:] + h.shape[1:])


def _increments(values, weights, nbrs, rows, use_mean_centres):
    """Neighbour values minus the local mean, or the value at the point itself. [rows, k, f]"""
    neighbours = values[nbrs]
    centres = weights[:, None, :] @ neighbours if use_mean_centres else values[rows, None]
    return neighbours - centres


def integrated_energy(basis, measure, kernel, neighbours, bandwidths, use_mean_centres):
    """
    Weak function Laplacian ∫ Γ(φ_a, φ_b) dμ, without the per-point [n, m, m] array.

    Stack the increments φ(j) − c_i(φ) of every step i → j as the rows of a
    matrix D, with weights w = μ_i P_ij / (2ρ_i). Then the energy is Dᵀ diag(w) D.
    The kernel is either [n, k] with neighbours [n, k], or [num_edges] with
    an edge_index [2, num_edges].
    """
    mass = measure / 2 if bandwidths is None else measure / (2 * bandwidths)
    if kernel.ndim == 1:
        j, i = neighbours
        centres = basis
        if use_mean_centres:
            centres = index_sum(kernel[:, None] * basis[j], i, len(basis))

    def energy(rows):
        if kernel.ndim == 2:
            differences = _increments(basis, kernel[rows], neighbours[rows], rows, use_mean_centres)
            differences = differences.reshape(-1, basis.shape[1])
            weights = (mass[rows, None] * kernel[rows]).reshape(-1)
        else:
            differences = basis[j[rows]] - centres[i[rows]]
            weights = mass[i[rows]] * kernel[rows]
        return differences.T @ (weights[:, None] * differences)

    # Each block of points or edges contributes one [m, m] matrix.
    width = basis.shape[1] * (kernel.shape[1] if kernel.ndim == 2 else 1)
    total = sum(energy(rows) for rows in row_blocks(len(kernel), width, basis))
    return (total + total.T) / 2


def carre_du_champ_graph(
    f, h, diffusion_kernel, edge_index, bandwidths=None, use_mean_centres=True,
    *, block_bytes=1024**2,
):
    """
    General carré du champ computation between two arbitrary functions (General Graph).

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
        Diffusion weights. Assumed to be row-stochastic.
        Shape: [num_edges]
    edge_index : array
        Source-target index pairs.
        row 0: source j, row 1: target i.
        Shape: [2, num_edges]
    bandwidths : array, optional
        Local bandwidths ρ.
        Shape: [n]
    use_mean_centres : bool
        Whether to use local means as centres for covariance.
    block_bytes : int or None
        Memory budget for the per-edge outer products (default 1 MiB).
        None computes all edges at once.

    Returns
    -------
    cdc : array
        carré du champ (covariance) field.
        Shape: [n, f_shape, h_shape]
    """
    src, tgt = edge_index
    if is_torch(diffusion_kernel):
        from .torch_ops import edge_pairing

        rows = namespace(f).arange(len(f), device=f.device)
        return edge_pairing(f, h, diffusion_kernel, tgt, src, rows,
                            bandwidths, use_mean_centres, block_bytes)
    n = len(f)
    # Store the kernel as a sparse matrix P[i, j] so that the edges of each
    # point i are contiguous. Parallel edges are summed.
    P = sparse.csr_matrix((diffusion_kernel, (tgt, src)), shape=(n, n))
    return _graph_pairing(f, h, P, np.arange(n), bandwidths, use_mean_centres, block_bytes)


def step_pairing(f, h, rows, out, j, p, bandwidths, use_mean_centres, block_bytes):
    """
    Carré du champ at the points `rows`, from a list of steps sorted by out:
    step e goes from rows[out[e]] to j[e] with probability p[e].
    """
    if is_torch(p):
        from .torch_ops import edge_pairing

        return edge_pairing(f, h, p, out, j, rows, bandwidths, use_mean_centres,
                            block_bytes, sorted_rows=True)
    # The steps are already sorted by out, so they form a CSR matrix directly.
    row_starts = np.searchsorted(out, np.arange(len(rows) + 1))
    P = sparse.csr_matrix((p, j, row_starts), shape=(len(rows), len(f)))
    return _graph_pairing(f, h, P, rows, bandwidths, use_mean_centres, block_bytes)


def _graph_pairing(f, h, P, rows, bandwidths, use_mean_centres, block_bytes):
    """
    Carré du champ at the points `rows`, where row r of the sparse matrix P
    holds the transition probabilities out of point rows[r].
    """
    # Promote integers to float so that increments can be negative.
    dtype = np.result_type(f.dtype, h.dtype, P.dtype, np.float32)
    f_flat = f.reshape(len(f), -1)  # [n, f_flat]
    h_flat = h.reshape(len(h), -1)  # [n, h_flat]
    centre_f = P @ f_flat if use_mean_centres else f_flat[rows]  # [rows, f_flat]
    centre_h = P @ h_flat if use_mean_centres else h_flat[rows]  # [rows, h_flat]

    # Each edge contributes a [f_flat, h_flat] outer product. To bound memory,
    # process the edges in blocks, which stay sorted by their starting point.
    edge_bytes = dtype.itemsize * f_flat.shape[1] * h_flat.shape[1]
    block = P.nnz if block_bytes is None else block_bytes // edge_bytes
    block = max(1, block)

    edge_rows = np.repeat(np.arange(len(rows)), np.diff(P.indptr))
    cdc_flat = np.zeros((len(rows), f_flat.shape[1], h_flat.shape[1]), dtype=dtype)
    for start in range(0, P.nnz, block):
        edges = slice(start, start + block)
        i, j = edge_rows[edges], P.indices[edges]
        # Expectation of differences, as in carre_du_champ_knn.
        diff_f = np.subtract(f_flat[j], centre_f[i], dtype=dtype)  # [block, f_flat]
        diff_h = np.subtract(h_flat[j], centre_h[i], dtype=dtype)  # [block, h_flat]
        diff_f *= P.data[edges, None]
        # Sum the outer products [block, f_flat, h_flat] over each run of
        # edges with the same starting point.
        runs = np.flatnonzero(np.diff(i, prepend=-1))
        terms = diff_f[:, :, None] * diff_h[:, None, :]
        cdc_flat[i[runs]] += np.add.reduceat(terms, runs, axis=0)
        del terms  # free this block before allocating the next

    if bandwidths is None:
        cdc_flat /= 2
    else:
        cdc_flat /= 2 * np.asarray(bandwidths)[:, None, None]

    return cdc_flat.reshape((len(rows),) + f.shape[1:] + h.shape[1:])


def gamma_compound(gamma_coords, k):
    """
    Compute the k-th compound matrix submatrices and their determinants for each point.

    The pairing may be rectangular, Γ(x_i, y_a), for example between the
    coordinates of a sample and the pullback of coordinates on another sample.

    Parameters
    ----------
    gamma_coords : array
        Coordinate carré du champ matrices at each point Γ(x_i, y_a).
        Shape: [n, d, e]
    k : int
        Form degree.

    Returns
    -------
    submatrices : array
        k×k submatrices for each point and combination pair.
        Shape: [n, Cd, Ce, k, k] where Cd = comb(d, k), Ce = comb(e, k)
    dets : array
        k-th compound matrix determinant for each point det(Γ(x_J, y_{J'})).
        Shape: [n, Cd, Ce]
        Entry [p, a, b] is det(Γ[p][J_a, J'_b]) where J_a, J'_b are
        k-combinations in lex order.
    """
    n, d, e = gamma_coords.shape
    det = namespace(gamma_coords).linalg.det

    if k == 0:
        # Convention: 0th compound = 1
        if is_torch(gamma_coords):
            return gamma_coords.new_empty(n, 1, 1, 0, 0), gamma_coords.new_ones(n, 1, 1)
        submatrices = np.empty((n, 1, 1, 0, 0), dtype=gamma_coords.dtype)
        dets = np.ones((n, 1, 1), dtype=gamma_coords.dtype)
        return submatrices, dets

    if k == 1:
        # 1st compound is just the original matrix
        return gamma_coords[:, :, :, None, None], gamma_coords

    if k == d == e:
        # dth compound = determinant of the whole matrix
        return gamma_coords[:, None, None], det(gamma_coords)[:, None, None]

    rows = indices(get_wedge_basis_indices(d, k), gamma_coords)  # (Cd, k)
    cols = indices(get_wedge_basis_indices(e, k), gamma_coords)  # (Ce, k)

    # Slice out [n, Cd, Ce] lots of k×k submatrices
    submatrices = gamma_coords[:, rows[:, None, :, None], cols[None, :, None, :]]
    return submatrices, det(submatrices)


def gamma_02(gamma_coords):
    """
    Create expanded carré du champ tensor for full (0,2)-tensors.

    Γ_{0,2}(dx_j ⊗ dx_k, dy_J ⊗ dy_K) = Γ(x_j, y_J) Γ(x_k, y_K)

    Parameters
    ----------
    gamma_coords : array
        Coordinate carré du champ matrices at each point Γ(x_i, y_a).
        Shape: [n, d, e]

    Returns
    -------
    gamma_02 : array
        Expanded Γ matrix with the index pairs (j, k) and (J, K) flattened.
        Shape: [n, d*d, e*e]
    """
    n, d, e = gamma_coords.shape

    # Shape: (n, d, e), (n, d, e) -> (n, d, d, e, e)
    expanded = contract("pjJ,pkK->pjkJK", gamma_coords, gamma_coords)
    return expanded.reshape(n, d * d, e * e)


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
        Coordinate carré du champ matrices at each point Γ(x_i, y_a).
        Shape: [n, d, e]

    Returns
    -------
    sym_gamma : array
        Symmetric Γ matrix with proper off-diagonal weighting.
        Shape: [n, d_sym, e_sym] where d_sym = d * (d + 1) / 2
    """
    _, d, e = gamma_coords.shape
    j1, j2 = indices(get_symmetric_basis_indices(d), gamma_coords).T
    k1, k2 = indices(get_symmetric_basis_indices(e), gamma_coords).T

    def gamma(rows, cols):
        return gamma_coords[:, rows[:, None], cols]

    sym_gamma = 0.5 * (gamma(j1, k1) * gamma(j2, k2) + gamma(j1, k2) * gamma(j2, k1))

    # Weight 1 for diagonal-diagonal, 2 for diagonal-off-diagonal or
    # off-diagonal-diagonal, 4 for off-diagonal-off-diagonal.
    weight_matrix = (1 + (j1 != j2))[:, None] * (1 + (k1 != k2))
    return sym_gamma * weight_matrix

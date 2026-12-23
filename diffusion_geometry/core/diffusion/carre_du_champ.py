# from .basis_utils import get_wedge_basis_indices, get_symmetric_basis_indices
import numpy as np
from opt_einsum import contract
from scipy import sparse

from diffusion_geometry._array import (
    arange,
    index_sum,
    indices,
    is_torch,
    map_blocks,
    map_rows,
    namespace,
    ones,
)
from diffusion_geometry.utils.basis_utils import (
    get_symmetric_basis_indices,
    kp1_children_and_signs,
)


def carre_du_champ_knn(
    f, h, diffusion_kernel, nbr_indices, bandwidths=None, use_mean_centres=True, rows=None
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
    rows : int array, optional
        Points p at which to evaluate Γ, by default all n.

    Returns
    -------
    cdc : array
        carré du champ (covariance) field.
        Shape: [rows, f_shape, h_shape]
    """
    # Differences are formed before multiplying, rather than E(fh) - E(f)E(h),
    # to avoid catastrophic cancellation.
    n, k = diffusion_kernel.shape
    f_flat = f.reshape(n, -1)  # [n, f_flat]
    h_flat = h.reshape(n, -1)  # [n, h_flat]

    def covariance(block):
        p = block if rows is None else rows[block]
        weights, nbrs = diffusion_kernel[p], nbr_indices[p]
        diff_f = _increments(f_flat, weights, nbrs, p, use_mean_centres)
        diff_h = diff_f if f is h else _increments(h_flat, weights, nbrs, p, use_mean_centres)
        # ∑_k w_{pk} (f_k - \bar{f}_p)(h_k - \bar{h}_p), as one matrix product per point.
        cov = diff_f.swapaxes(1, 2) @ (weights[:, :, None] * diff_h)
        return cov / (2 if bandwidths is None else 2 * bandwidths[p, None, None])

    # Only one block of points holds its neighbours' values at a time.
    width = k * (f_flat.shape[1] + h_flat.shape[1])
    size = n if rows is None else len(rows)
    cdc_flat = map_rows(covariance, size, width, diffusion_kernel)
    return cdc_flat.reshape((size,) + f.shape[1:] + h.shape[1:])


def _increments(values, weights, nbrs, rows, use_mean_centres):
    """Neighbour values minus the local mean, or the value at the point itself. [rows, k, f]"""
    neighbours = values[nbrs]
    centres = weights[:, None, :] @ neighbours if use_mean_centres else values[rows, None]
    return neighbours - centres


def integrated_energy(
    basis, measure, kernel, neighbours, bandwidths, use_mean_centres, rows=None
):
    """
    Weak function Laplacian ∫ Γ(φ_a, φ_b) dμ, without the per-point [n, m, m] array.

    Stack the increments φ(j) − c_i(φ) of every step i → j as the rows of a
    matrix D, with weights w = μ_i P_ij / (2ρ_i). Then the energy is Dᵀ diag(w) D.
    The kernel is either [n, k] with neighbours [n, k], or [num_edges] with
    an edge_index [2, num_edges]. For the former, rows restricts the integral
    to some of the points.
    """
    mass = measure / 2 if bandwidths is None else measure / (2 * bandwidths)
    if kernel.ndim == 1:
        j, i = neighbours
        centres = basis
        if use_mean_centres:
            centres = index_sum(kernel[:, None] * basis[j], i, len(basis))

    def energy(block):
        if kernel.ndim == 2:
            p = block if rows is None else rows[block]
            differences = _increments(basis, kernel[p], neighbours[p], p, use_mean_centres)
            differences = differences.reshape(-1, basis.shape[1])
            weights = (mass[p, None] * kernel[p]).reshape(-1)
        else:
            differences = basis[j[block]] - centres[i[block]]
            weights = mass[i[block]] * kernel[block]
        return differences.T @ (weights[:, None] * differences)

    # Each block of points or edges contributes one [m, m] matrix.
    width = basis.shape[1] * (kernel.shape[1] if kernel.ndim == 2 else 1)
    size = len(kernel) if rows is None or kernel.ndim == 1 else len(rows)
    total = sum(map_blocks(energy, size, width, basis))
    return (total + total.T) / 2


def carre_du_champ_graph(
    f, h, diffusion_kernel, edge_index, bandwidths=None, use_mean_centres=True,
    *, block_bytes=1024**2, rows=None,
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
    rows : int array, optional
        Points p at which to evaluate Γ, by default all n.

    Returns
    -------
    cdc : array
        carré du champ (covariance) field.
        Shape: [rows, f_shape, h_shape]
    """
    n = len(f)
    src, tgt = edge_index
    if rows is None:
        rows = arange(n, like=f)
    elif bandwidths is not None:
        bandwidths = bandwidths[rows]
    if is_torch(diffusion_kernel):
        from .torch_ops import edge_pairing

        if len(rows) < n:
            # Keep the edges of these points, numbered by their position in rows.
            position = rows.new_full((n,), -1).index_copy_(0, rows, arange(len(rows), like=f))
            kept = position[tgt] >= 0
            src, tgt, diffusion_kernel = src[kept], position[tgt[kept]], diffusion_kernel[kept]
        return edge_pairing(f, h, diffusion_kernel, tgt, src, rows,
                            bandwidths, use_mean_centres, block_bytes)
    # Store the kernel as a sparse matrix P[i, j] so that the edges of each
    # point i are contiguous. Parallel edges are summed.
    P = sparse.csr_matrix((diffusion_kernel, (tgt, src)), shape=(n, n))[rows]
    return _graph_pairing(f, h, P, rows, bandwidths, use_mean_centres, block_bytes)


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


def compound_matrix(gamma_coords, k):
    """
    Compute the k-th compound matrix at each point: all k×k minors of Γ.

    These are the inner products of the k-forms dx_J = dx_{j_1} ∧ ... ∧ dx_{j_k},
    ⟨dx_J, dy_{J'}⟩ = det(Γ(x_J, y_{J'})).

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
    minors : array
        Entry [p, a, b] is det(Γ[p][J_a, J'_b]), where J_a and J'_b are
        k-combinations in lexicographic order.
        Shape: [n, Cd, Ce] where Cd = comb(d, k), Ce = comb(e, k)
    """
    n, d, e = gamma_coords.shape
    if k == 0:
        # Convention: the 0th compound is 1
        return ones(n, gamma_coords)[:, None, None]

    # Build the degrees up one at a time, starting from Γ itself. Expanding each
    # minor along its first row j_1 leaves minors of the previous degree:
    # det(Γ[J, J']) = ∑_r (-1)^r Γ(x_{j_1}, y_{j'_r}) det(Γ[J \ j_1, J' \ j'_r])
    minors = gamma_coords
    for degree in range(2, k + 1):
        _, rows, row_children, _ = kp1_children_and_signs(d, degree - 1)
        _, cols, col_children, signs = kp1_children_and_signs(e, degree - 1)
        cols, col_children = indices(cols, gamma_coords), indices(col_children, gamma_coords)
        first_rows = gamma_coords[:, indices(rows[:, 0], gamma_coords)]
        remaining = minors[:, indices(row_children[:, 0], gamma_coords)]
        minors = sum(
            int(signs[r]) * first_rows[:, :, cols[:, r]] * remaining[:, :, col_children[:, r]]
            for r in range(degree)
        )
    return minors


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

# from .basis_utils import get_wedge_basis_indices, get_symmetric_basis_indices
import numpy as np
from opt_einsum import contract
from scipy import sparse

from diffusion_geometry._array import indices, is_torch, namespace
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
    if is_torch(diffusion_kernel):
        def increments(values):
            values = values.reshape(len(values), -1)
            neighbours = values[nbr_indices]
            centre = diffusion_kernel[:, None, :] @ neighbours if use_mean_centres else values[:, None]
            return neighbours - centre

        df = increments(f)
        dh = df if f is h else increments(h)
        # One matrix product per point, with no neighbour × F × H array.
        covariance = df.transpose(1, 2) @ (diffusion_kernel[..., None] * dh)
        covariance = covariance / (2 if bandwidths is None else 2 * bandwidths[:, None, None])
        return covariance.reshape((len(f),) + f.shape[1:] + h.shape[1:])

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
        Above this many bytes of edge outer products (default 1 MiB),
        NumPy splits the reduction into blocks and torch uses grouped
        matrix products. None materialises all edge products at once.

    Returns
    -------
    ndarray, shape (n, *F, *H)
        Pairing of every component of f with every component of h.
    """
    neighbours, vertices = edge_index
    if is_torch(diffusion_kernel):
        from .torch_ops import edge_pairing

        rows = namespace(f).arange(len(f), device=f.device)
        return edge_pairing(f, h, diffusion_kernel, vertices, neighbours, rows,
                            bandwidths, use_mean_centres, block_bytes)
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
    Pair coordinate k-forms by taking k × k minors of Γ.

    Parameters
    ----------
    gamma_coords : array
        Pairings Γ(dxᵢ, dyₐ) at each point. For a single frame, x = y.
        Shape: [n, d, e]
    k : int
        Form degree.

    Returns
    -------
    submatrices : array
        Γ[I, J] for increasing k-tuples I and J in lexicographic order.
        Shape: [n, comb(d, k), comb(e, k), k, k]
    dets : array
        Each determinant pairs the wedge products dx_I and dy_J.
        Shape: [n, comb(d, k), comb(e, k)]
    """
    n, d, e = gamma_coords.shape

    # The empty determinant is one. Each 1 × 1 minor is its only entry.
    if k == 0:
        if is_torch(gamma_coords):
            return gamma_coords.new_empty(n, 1, 1, 0, 0), gamma_coords.new_ones(n, 1, 1)
        submatrices = np.empty((n, 1, 1, 0, 0), dtype=gamma_coords.dtype)
        return submatrices, np.ones((n, 1, 1), dtype=gamma_coords.dtype)
    if k == 1:
        return gamma_coords[..., None, None], gamma_coords

    # In top degree a square pairing has just one minor, the whole matrix.
    if k == d == e:
        return gamma_coords[:, None, None], namespace(gamma_coords).linalg.det(gamma_coords)[:, None, None]

    # Choose the row and column tuples independently. Keep the two
    # k-indices last so det sees a batch of square matrices.
    rows = indices(get_wedge_basis_indices(d, k), gamma_coords)
    columns = indices(get_wedge_basis_indices(e, k), gamma_coords)
    submatrices = gamma_coords[:, rows[:, None, :, None], columns[None, :, None, :]]
    return submatrices, namespace(gamma_coords).linalg.det(submatrices)


def gamma_02(gamma_coords):
    """
    Pair tensor products one factor at a time.

    Parameters
    ----------
    gamma_coords : array
        Coordinate pairings Γ(dxᵢ, dyₐ) at each point.
        Shape: [n, d, e]

    Returns
    -------
    gamma_02 : array
        Entry (ij, ab) pairs dxᵢ ⊗ dxⱼ with dyₐ ⊗ dyᵦ.
        Shape: [n, d*d, e*e]
    """
    n, d, e = gamma_coords.shape

    # At point p, multiply Γ(i, a) by Γ(j, b). Group the two x indices
    # and the two y indices so each pair flattens to one tensor index.
    products = contract("pia,pjb->pijab", gamma_coords, gamma_coords)
    return products.reshape(n, d * d, e * e)


def gamma_02_sym(gamma_coords):
    """
    Pair symmetric tensors stored by their upper triangular entries.

    Parameters
    ----------
    gamma_coords : array
        Coordinate pairings Γ(dxᵢ, dyₐ) at each point.
        Shape: [n, d, e]

    Returns
    -------
    sym_gamma : array
        Pairings of symmetric basis elements, including both copies of
        each off-diagonal entry.
        Shape: [n, d*(d+1)/2, e*(e+1)/2]
    """
    _, d, e = gamma_coords.shape
    i, j = indices(get_symmetric_basis_indices(d), gamma_coords).T
    a, b = indices(get_symmetric_basis_indices(e), gamma_coords).T

    def pairing(rows, columns):
        return gamma_coords[:, rows[:, None], columns]

    # Average the two ways of pairing the factors, (i,a)(j,b) and (i,b)(j,a).
    products = pairing(i, a) * pairing(j, b) + pairing(i, b) * pairing(j, a)

    # Each off-diagonal coefficient represents both orders in the full
    # tensor. Counting both frames gives multiplicities 1, 2 or 4.
    multiplicity = (1 + (i != j))[:, None] * (1 + (a != b))
    return products * (multiplicity / 2)

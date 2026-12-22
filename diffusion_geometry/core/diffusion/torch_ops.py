"""Device-native neighbour search, spectral trials and reductions on edges."""

import math
import warnings

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import reverse_cuthill_mckee

from diffusion_geometry._array import asarray, eigh, indices, to_numpy

from .diffusion_process import cpu_neighbours


def tune_bandwidth(entries, grid):
    """Find the steepest log-log slope, differentiating only its endpoints."""
    # Reduce contiguous rows of edges. Limit temporary storage to a block
    # of grid points, instead of saving all 80 exponentials per edge.
    edges = -entries.flatten()
    with torch.no_grad():
        block = max(1, (16 * 1024**2) // (edges.numel() * edges.element_size()))
        averages = torch.cat([(edges / eps[:, None]).exp_().mean(1) for eps in grid.split(block)])
        slopes = averages.log().diff() / grid.log().diff()
        start = slopes.argmax()
    pair = grid[start + torch.arange(2, device=grid.device)]
    means = (edges / pair[:, None]).exp().mean(1)
    slope = (means[1].log() - means[0].log()) / (pair[1].log() - pair[0].log())
    return pair[0], 2 * slope


def _native_search(x, k, block_size):
    """
    Distances and indices of the k nearest points, for a block of query rows at a time.

    Matrix products screen for candidates far faster than direct differences,
    but |q|² + |x|² − 2q·x loses digits to rounding. Subtracting the largest
    possible error gives lower bounds. The candidates with the smallest bounds
    are then measured exactly, and the answer is certain if the k-th distance
    is below every remaining bound. Other queries fall back to direct differences.
    """
    if block_size is None:
        # Keep the distance table within 64 MiB, down to a single query.
        block_size = max(1, (64 * 1024**2) // (len(x) * x.element_size()))
    if block_size <= 0:
        raise ValueError("knn_block_size must be positive")
    n, d = x.shape
    # The median is a central point that far outliers cannot move.
    centred = x - x.median(0).values
    shrink = 1 - (d + 8) * torch.finfo(x.dtype).eps
    norms = shrink * (centred**2).sum(1)
    count = min(n, 2 * k)

    def search(rows):
        queries = x[rows]
        bounds = (norms[rows, None] + norms).addmm_(centred[rows], centred.T, alpha=-2)
        bounds, candidates = bounds.topk(count, largest=False)
        exact = torch.linalg.vector_norm(queries[:, None] - x[candidates], dim=-1)
        distances, order = exact.topk(k, largest=False)
        found = candidates.gather(1, order)
        if count < n:
            unsure = ~(distances[:, -1] ** 2 <= bounds[:, -1])
            if unsure.any():
                table = torch.cdist(
                    queries[unsure], x, compute_mode="donot_use_mm_for_euclid_dist")
                distances[unsure], found[unsure] = table.topk(k, largest=False)
        return distances, found

    blocks = [search(slice(i, i + block_size)) for i in range(0, n, block_size)]
    return tuple(torch.cat(parts) for parts in zip(*blocks))


def _keops_indices(x, k):
    """Indices of the k nearest points, fusing distances and selection in KeOps."""
    if x.device.type not in ("cpu", "cuda"):
        raise ValueError("KeOps requires a CPU or CUDA tensor")
    try:
        from pykeops.torch import LazyTensor
    except ImportError as exc:
        raise ImportError("Install diffusion_geometry[keops] to use knn_backend='keops'.") from exc

    queries = LazyTensor(x.contiguous()[:, None, :])
    candidates = LazyTensor(x.contiguous()[None, :, :])
    squared = ((queries - candidates) ** 2).sum(-1)
    backend = "GPU" if x.is_cuda else "CPU"
    return squared.argKmin(k, dim=1, backend=backend).reshape(len(x), k).long()


def neighbours(x, k, block_size=None, *, backend="native"):
    """
    k nearest neighbours of each point, with distances differentiable in x.

    Choosing the neighbours is discrete, so gradients flow only through the
    distances to the chosen points.
    """
    n = len(x)
    if x.ndim != 2 or not n or not 1 <= k <= n:
        raise ValueError("Expected a point matrix and 1 <= knn_kernel <= n.")
    with torch.no_grad():
        if backend == "native":
            # A tree on the CPU beats comparing all pairs on the GPU for many points in
            # low dimension, for example 0.2 s against 1.9 s for 100,000 points in 3D.
            if not x.is_cuda or (x.shape[1] <= 4 and n >= 10_000):
                distances, j = cpu_neighbours(to_numpy(x), k)
                distances, j = asarray(distances, x), indices(j, x)
            else:
                distances, j = _native_search(x, k, block_size)
            if not x.requires_grad:
                # Recomputing the distances would need an [n, k, d] array.
                return distances, j
        elif backend == "keops":
            if block_size is not None:
                raise ValueError("knn_block_size applies only to native search")
            j = _keops_indices(x, k)
        else:
            raise ValueError("Expected knn_backend='native' or 'keops'")
    return torch.linalg.vector_norm(x[:, None] - x[j], dim=-1), j


def symmetric_degrees(j, p):
    """Row sums of K = (P + Pᵀ)/2, including repeated neighbours."""
    incoming = p.new_zeros(len(p)).index_add(0, j.flatten(), p.flatten())
    return (p.sum(1) + incoming) / 2


def symmetric_kernel(j, p):
    """Sparse K = (P + Pᵀ)/2 and its row sums, as in build_symmetric_kernel_matrix."""
    n = len(p)
    i = torch.arange(n, device=p.device)[:, None].expand_as(j)
    edges = torch.stack((i.flatten(), j.flatten()))
    # Each step i → j contributes P[i, j] / 2 to both (i, j) and (j, i).
    entries = torch.cat((edges, edges.flip(0)), dim=1)
    values = p.flatten().repeat(2) / 2
    matrix = torch.sparse_coo_tensor(entries, values, (n, n), check_invariants=True)
    return matrix.coalesce(), symmetric_degrees(j, p)


def leading_eigenvectors(matrix, count, max_iterations=100):
    """
    Eigenvectors of the largest eigenvalues of a sparse symmetric matrix
    with spectrum in [-1, 1], largest first.

    Chebyshev polynomials stay within [-1, 1] on an interval and grow quickly
    outside it. Applying one that is small on the unwanted interval [-1, low]
    amplifies the leading modes in a block of vectors, using only products
    with the matrix. Diagonalising the matrix on the block then improves low.
    """
    n, eps = len(matrix), torch.finfo(matrix.dtype).eps
    # Spare vectors separate the last wanted mode from the unwanted ones.
    width = min(n, count + max(8, count // 2))
    # Start from a fixed block, so the same data gives the same basis.
    generator = torch.Generator(device=matrix.device).manual_seed(0)
    block = torch.randn(n, width, generator=generator, dtype=matrix.dtype, device=matrix.device)
    low, error = 0.0, math.inf
    for _ in range(max_iterations):
        # Map [-1, low] to [-1, 1]. Choose the degree to amplify eigenvalue 1
        # by 1/√eps, which keeps the block well conditioned.
        centre, radius = (low - 1) / 2, (low + 1) / 2
        degree = max(2, int(math.acosh(eps**-0.5) / math.acosh((1 - centre) / radius)))
        previous, block = block, (matrix @ block - centre * block) / radius
        for _ in range(degree - 1):
            previous, block = block, 2 / radius * (matrix @ block - centre * block) - previous
        block = torch.linalg.qr(block).Q
        image = matrix @ block
        values, rotation = eigh(block.T @ image)
        block, image = block @ rotation, image @ rotation
        residuals = torch.linalg.vector_norm(image - values * block, dim=0)
        previous_error, error = error, residuals[-count:].max().item()
        # Rounding errors accumulate with the degree. They also grow with n, by an
        # amount that depends on the machine, so stop when a small error stalls.
        stalled = previous_error / 2 < error < eps**0.5
        if error <= max(20, degree) * eps or stalled:
            break
        low = min(values[0].item(), 1 - 4 * eps)
    else:
        warnings.warn("The eigenfunction basis did not fully converge.")
    return block[:, -count:].flip(1)


def _nearby_positions(i, j, n):
    """
    Renumber the vertices of a graph so that neighbours have similar numbers.

    Vertex v moves to position[v]. A product with the matrix of the graph then
    reads nearby rows from the cache, and is about twice as fast.
    """
    graph = sparse.csr_matrix((np.ones(len(i)), (to_numpy(i), to_numpy(j))), shape=(n, n))
    order = reverse_cuthill_mckee(graph, symmetric_mode=True)
    return indices(np.argsort(order), i)


def eigenfunctions(kernel, degrees, count):
    """Leading modes of D⁻¹ᐟ² K D⁻¹ᐟ² in the degree probability measure."""
    n = len(degrees)
    count = min(n, max(1, int(count)))
    scale = degrees.rsqrt()
    # The iterative solver has no backward pass. Use a supplied trial basis
    # for large training runs.
    if n >= 3 * count and kernel.is_sparse and not kernel.requires_grad:
        kernel = kernel.coalesce()
        i, j = kernel.indices()
        values = kernel.values() * scale[i] * scale[j]
        position = _nearby_positions(i, j, n)
        symmetric = torch.sparse_coo_tensor(
            position[kernel.indices()], values, kernel.shape, check_invariants=False
        ).to_sparse_csr()
        vectors = leading_eigenvectors(symmetric, count)[position]
    else:
        matrix = scale[:, None] * kernel.to_dense() * scale[None, :]
        _, vectors = torch.linalg.eigh(matrix)
        vectors = vectors[:, -count:].flip(1)
    basis = (degrees.sum() / degrees).sqrt()[:, None] * vectors
    return basis * torch.where(basis[0] < 0, -1, 1)


def _grouped_products(rows, left, right, n, sorted_rows):
    """
    Sum outer products by row without an edge × F × H temporary.

    Pack consecutive edges of a row into groups of the average degree.
    Each row wastes less than one group, even next to a high-degree hub.
    Multiply each group as one F × k by k × H matrix product.
    """
    width = max(1, len(rows) // n)
    order = None if sorted_rows else rows.argsort()
    ordered = rows if sorted_rows else rows[order]
    counts = torch.zeros(n, device=rows.device, dtype=torch.long)
    counts.scatter_add_(0, rows, torch.ones_like(rows))
    groups = (counts + width - 1) // width
    owners = torch.arange(n, device=rows.device).repeat_interleave(groups)

    # Position within the packed arrays equals the original sorted position
    # plus the total padding of earlier rows.
    padding = groups * width - counts
    offsets = padding.cumsum(0) - padding
    positions = torch.arange(len(rows), device=rows.device) + offsets[ordered]
    if order is not None:
        positions = torch.empty_like(positions).scatter_(0, order, positions)

    def pack(values):
        packed = values.new_zeros(len(owners) * width, values.shape[1])
        packed.index_copy_(0, positions, values)
        return packed.view(len(owners), width, values.shape[1])

    products = pack(left).transpose(1, 2) @ pack(right)
    return products.new_zeros(n, *products.shape[1:]).index_add_(0, owners, products)


def edge_pairing(f, h, p, i, j, centres, rho, mean, block_bytes=None, *, sorted_rows=False):
    """
    Carré du champ on a list of edges, as in carre_du_champ_graph.

    Edge e is a step from point centres[i[e]] to point j[e] with probability
    p[e], and contributes to output row i[e].

    Parameters
    ----------
    f, h : tensor
        Functions with arbitrary trailing dimensions.
        Shape: [n, ...]
    p, i, j : tensor
        Transition probabilities, output rows and destinations.
        Shape: [num_edges]
    centres : tensor
        Starting point of each output row.
        Shape: [rows]
    rho : tensor, optional
        Local bandwidths ρ of the output rows.
        Shape: [rows]
    mean : bool
        Whether to use local means as centres for covariance.
    block_bytes : int, optional
        If the per-edge outer products would exceed this many bytes,
        sum them with batched matrix products instead.

    Returns
    -------
    cdc : tensor
        Shape: [rows, f_shape, h_shape]
    """
    if block_bytes is not None and block_bytes <= 0:
        raise ValueError("block_bytes must be positive")
    n = len(centres)

    def increments(values):
        x = values.reshape(len(values), -1)
        destinations = x[j]
        if not mean:
            return destinations - x[centres[i]]
        centre = x.new_zeros(n, x.shape[1]).index_add_(0, i, p[:, None] * destinations)
        return destinations - centre[i]

    dx = increments(f)
    dy = dx if f is h else increments(h)
    weighted = p[:, None] * dx
    product_bytes = len(p) * dx.element_size() * dx.shape[1] * dy.shape[1]
    if block_bytes is None or product_bytes <= block_bytes or min(dx.shape[1], dy.shape[1]) == 1:
        # Scalar multiplication never expands the larger input.
        products = weighted[:, :, None] * dy[:, None, :]
        result = products.new_zeros(n, *products.shape[1:]).index_add_(0, i, products)
    else:
        result = _grouped_products(i, weighted, dy, n, sorted_rows)
    result = result / (2 if rho is None else 2 * rho[:, None, None])
    return result.reshape((n,) + f.shape[1:] + h.shape[1:])

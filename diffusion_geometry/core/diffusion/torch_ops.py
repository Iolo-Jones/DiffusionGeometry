"""Device-native neighbour search, spectral trials and reductions on edges."""

import math
import warnings

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import reverse_cuthill_mckee

from diffusion_geometry._array import asarray, eigh, indices, to_numpy

from .diffusion_process import cpu_neighbours


def _native_search(x, k, block_size):
    """
    Distances and indices of the k nearest points, for a block of query rows at a time.

    Matrix products screen for candidates far faster than direct differences,
    but |q|² + |x|² − 2q·x loses digits to rounding. Subtracting the largest
    possible error gives lower bounds. The candidates with the smallest bounds
    are then measured exactly, and the answer is certain if the k-th distance
    is below every remaining bound. Other queries fall back to direct differences.
    """
    n, d = x.shape
    count = min(n, 2 * k)
    if block_size is None and n <= 512:
        # Direct differences are cheap in a small batch, and need no check on the CPU.
        table = torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist")
        return table.topk(k, largest=False)
    if block_size is None:
        # Keep the distance table and the candidates within 64 MiB, down to a single query.
        width = max(n, count * d)
        block_size = max(1, (64 * 1024**2) // (width * x.element_size()))
    if block_size <= 0:
        raise ValueError("knn_block_size must be positive")
    # The median is a central point that far outliers cannot move.
    centred = x - x.median(0).values
    shrink = 1 - (d + 8) * torch.finfo(x.dtype).eps
    norms = shrink * (centred**2).sum(1)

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

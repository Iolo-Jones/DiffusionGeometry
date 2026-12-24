"""Nearest neighbours of every point, by the fastest search for the size and device of the data."""

from importlib.util import find_spec
from warnings import warn

import numpy as np
from scipy.spatial import KDTree
from sklearn.neighbors import NearestNeighbors

from diffusion_geometry._array import asarray, indices, is_torch, namespace, to_numpy
from diffusion_geometry._blocks import blas_threads, row_blocks

# From this many points on, comparing all pairs in blocks on a GPU takes over half a
# second. A tree or KeOps is then up to ten times faster, which repays the half second
# that KeOps needs to start.
LARGE = 50_000


def knn_graph(data_matrix: np.ndarray, knn_kernel: int = 32):
    """
    Computes k-nearest neighbor graph.

    Choosing the neighbours is discrete, so gradients flow only through the
    distances to the chosen points.

    Parameters
    ----------
    data_matrix : array
        Input data coordinates.
        Shape: [n, d]
    knn_kernel : int
        Number k of neighbours, including the point itself. At most n are used.

    Returns
    -------
    nbr_distances : array
        Distances to neighbors, in increasing order.
        Shape: [n, k]
    nbr_indices : array
        Indices of neighbors.
        Shape: [n, k]
    """
    x = data_matrix if is_torch(data_matrix) else np.asarray(data_matrix)
    if x.ndim != 2 or not len(x) or knn_kernel < 1:
        raise ValueError("Expected a matrix with one point per row, and knn_kernel >= 1.")
    k = min(knn_kernel, len(x))
    if not is_torch(x):
        return _cpu_search(x, k)

    n, d = x.shape
    points = x.detach()
    if not x.is_cuda or (n >= LARGE and d <= 4):
        distances, nbrs = _cpu_search(to_numpy(points), k)
        distances, nbrs = asarray(distances, points), indices(nbrs, points)
    elif n >= LARGE and d + 2 * k <= 128 and find_spec("pykeops"):
        # Each query of KeOps holds d coordinates, k distances and k indices. With more
        # than about 128 numbers it slows down sharply, by 17 times for k = 128.
        distances, nbrs = _keops_search(points, k)
    else:
        distances, nbrs = _gpu_search(points, k)
    if x.requires_grad:
        distances = namespace(x).linalg.vector_norm(x[:, None] - x[nbrs], dim=-1)
    return distances, nbrs


def _cpu_search(x, k):
    """
    A tree rules out most pairs of points in low dimension. In higher dimensions
    it has to visit nearly all of them, and comparing all pairs with matrix
    products is up to 30 times faster.
    """
    if x.shape[1] <= 8:
        return KDTree(x).query(x, np.arange(1, k + 1), workers=blas_threads())
    # Matrix products lose digits to rounding when the points are far from the origin.
    x = x - x.mean(0)
    return NearestNeighbors(n_neighbors=k, algorithm="brute").fit(x).kneighbors(x)


def _gpu_search(x, k):
    """
    Compare all pairs of points, for a block of query rows at a time.

    Matrix products screen for candidates far faster than direct differences,
    but |q|² + |x|² − 2q·x loses digits to rounding. Subtracting the largest
    possible error gives lower bounds. The candidates with the smallest bounds
    are then measured exactly, and the answer is certain if the k-th distance
    is below every remaining bound. Other queries fall back to direct differences.
    """
    torch = namespace(x)
    n, d = x.shape
    count = min(n, 2 * k)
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
                    queries[unsure], x, compute_mode="donot_use_mm_for_euclid_dist"
                )
                distances[unsure], found[unsure] = table.topk(k, largest=False)
        return distances, found

    # Each query needs a row of the distance table and its candidates.
    blocks = map(search, row_blocks(n, max(n, count * d), x))
    return tuple(map(torch.cat, zip(*blocks)))


def _keops_search(x, k):
    """Compare all pairs of points in KeOps, which never stores the distance table."""
    x = x.contiguous()
    try:
        from pykeops.torch import LazyTensor

        squares = ((LazyTensor(x[:, None]) - LazyTensor(x[None])) ** 2).sum(-1)
        # If KeOps chose the backend, it would crash Python on machines where it finds no CUDA.
        nbrs = squares.argKmin(k, dim=1, backend="GPU").reshape(len(x), k)
    except Exception as error:
        # Without a CUDA compiler, KeOps raises errors of several types.
        warn(f"KeOps does not work here, so the neighbour search is slower: {error!r}")
        return _gpu_search(x, k)
    return namespace(x).linalg.vector_norm(x[:, None] - x[nbrs], dim=-1), nbrs

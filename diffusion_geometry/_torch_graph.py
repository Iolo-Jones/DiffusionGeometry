"""Sparse incidence and vertex maps on a torch device."""

import torch

from ._array import asarray, indices
from .core.diffusion.torch_sparse import coo, row_entries


def incidence(columns, signs, width, like):
    rows = torch.arange(len(columns), device=like.device).repeat_interleave(len(signs))
    values = like.new_tensor(signs).repeat(len(columns))
    return coo(rows, columns.flatten(), values, (len(columns), width))


def edge_columns(edges, n, i, j):
    """The two orientations occupy columns 2r and 2r+1 of edge r."""
    keys = edges[:, 0] * n + edges[:, 1]
    query = torch.minimum(i, j) * n + torch.maximum(i, j)
    rank = torch.searchsorted(keys, query)
    if (rank == len(keys)).any() or (keys[rank] != query).any():
        raise ValueError("A source edge maps to a missing target edge.")
    return 2 * rank + (i > j)


def triangles(edges, n):
    """Follow paths in increasing (degree, vertex) order, then test closure."""
    # Direct every edge towards the higher degree. A star then has no
    # two-step paths to enumerate, whatever the index of its central vertex.
    degree = torch.bincount(edges.flatten(), minlength=n)
    a, b = edges.T
    flip = degree[a] > degree[b]
    i, j = torch.where(flip, b, a), torch.where(flip, a, b)
    order = i.argsort()
    i, j = i[order], j[order]
    offsets = torch.searchsorted(i, torch.arange(n + 1, device=i.device))
    first, second = row_entries(offsets, j)
    start, end = i[first], j[second]
    keys = a * n + b
    closing = torch.minimum(start, end) * n + torch.maximum(start, end)
    closed = torch.isin(closing, keys)

    # Restore the lexicographic order used by the pullback lookup.
    faces = torch.stack((start[closed], j[first[closed]], end[closed]), 1).sort(1).values
    rank = torch.searchsorted(keys, faces[:, 0] * n + faces[:, 1])
    return faces[(rank * n + faces[:, 2]).argsort()]


def complex_data(rates, measure):
    """Read reciprocal rates in the order (i,j), (j,i) for i < j."""
    mu = asarray(measure, rates)
    n = rates.shape[0]
    if mu.shape != (n,) or not n or not (mu.isfinite() & (mu > 0)).all():
        raise ValueError("Expected one finite positive mass per vertex")
    i, j = rates.indices()
    keys = i * n + j
    reverse = torch.searchsorted(keys, j * n + i)
    if (reverse == len(keys)).any() or (keys[reverse] != j * n + i).any():
        raise ValueError("Detailed balance requires reciprocal edges")
    keep = i < j
    edges = rates.indices().T[keep]
    directed = torch.stack((edges, edges.flip(1)), 1).reshape(-1, 2)
    values = rates.values()
    ordered = torch.stack((values[keep], values[reverse[keep]]), 1).flatten()
    return mu, edges, directed, ordered


def adjoint(matrix, source, target):
    i, j = matrix.indices()
    return coo(j, i, matrix.values() * target[i] / source[j], matrix.shape[::-1])


def pullback(source, target, mapping):
    mu = source.weights[0]
    sigma = indices(mapping, mu)
    n = len(target.weights[0])
    if sigma.shape != mu.shape or ((sigma < 0) | (sigma >= n)).any():
        raise ValueError("Expected one valid target index per source point")
    functions = incidence(sigma[:, None], [1], n, mu)
    i, j = sigma[source.directed_edges].T
    rows = torch.where(i != j)[0]
    cols = edge_columns(target.edges, n, i[rows], j[rows])
    edges = coo(rows, cols, mu.new_ones(len(rows)), (len(i), len(target.directed_edges)))

    # A sorted triple is determined by the rank of its first edge and
    # its final vertex. This avoids allocating a cubic lookup table.
    def key(faces):
        a, b, c = faces.T
        return (edge_columns(target.edges, n, a, b) // 2) * n + c

    faces, permutation = sigma[source.triangles].sort(1)
    keep = torch.where((faces.diff(dim=1) > 0).all(1))[0]
    rank = torch.searchsorted(key(target.triangles), key(faces[keep]))
    order = permutation[keep].argsort(1)
    signs = torch.where((order[:, 1] - order[:, 0]) % 3 == 1, 1, -1).to(mu)
    rows = 3 * keep[:, None] + torch.arange(3, device=mu.device)
    cols = 3 * rank[:, None] + order
    faces = coo(
        rows.flatten(),
        cols.flatten(),
        signs.repeat_interleave(3),
        (len(source.weights[2]), len(target.weights[2])),
    )
    return functions, edges, faces

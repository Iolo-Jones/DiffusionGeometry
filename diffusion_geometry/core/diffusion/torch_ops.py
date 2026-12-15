"""Device-native neighbour search, spectral trials and reductions on edges."""

import torch


def neighbours(x, k, block_size=None):
    """Search in row blocks, then differentiate only the selected distances."""
    n = len(x)
    if x.ndim != 2 or not n or not 1 <= k <= n:
        raise ValueError("Expected a point matrix and 1 <= knn_kernel <= n.")
    if block_size is None:
        # Keep the distance table within 64 MiB, down to a single query.
        block_size = max(1, (64 * 1024**2) // (n * x.element_size()))
    if block_size <= 0:
        raise ValueError("knn_block_size must be positive")
    with torch.no_grad():
        # Centre before the squared-distance expansion. Otherwise a large
        # common translation can swamp small distances in float32.
        centred = x - x.mean(0)
        rows = []
        for queries in centred.split(block_size):
            distances = torch.cdist(queries, centred)
            rows.append(distances.topk(k, largest=False).indices)
            del distances
        j = torch.cat(rows)
    return torch.linalg.vector_norm(x[:, None] - x[j], dim=-1), j


def symmetric_degrees(j, p):
    """Row sums of K = (P + Pᵀ)/2, including repeated neighbours."""
    incoming = p.new_zeros(len(p)).index_add(0, j.flatten(), p.flatten())
    return (p.sum(1) + incoming) / 2


def symmetric_kernel(j, p):
    n = len(p)
    i = torch.arange(n, device=p.device)[:, None].expand_as(j)
    edges = torch.stack((i.flatten(), j.flatten()))
    matrix = torch.sparse_coo_tensor(edges, p.flatten(), (n, n), check_invariants=True)
    return ((matrix + matrix.t()) * 0.5).coalesce(), symmetric_degrees(j, p)


def eigenfunctions(kernel, degrees, count):
    """Leading modes of D⁻¹ᐟ² K D⁻¹ᐟ² in the degree probability measure."""
    n = len(degrees)
    count = min(n, max(1, int(count)))
    scale = degrees.rsqrt()
    # LOBPCG requires at least three rows per requested mode. Its sparse
    # backward is unavailable. Use a supplied trial basis for large training runs.
    if n >= 3 * count and not kernel.requires_grad:
        i, j = kernel.indices()
        values = kernel.values() * scale[i] * scale[j]
        symmetric = torch.sparse_coo_tensor(
            kernel.indices(), values, kernel.shape, is_coalesced=True, check_invariants=False
        )
        _, vectors = torch.lobpcg(symmetric, k=count, largest=True)
    else:
        matrix = scale[:, None] * kernel.to_dense() * scale[None, :]
        _, vectors = torch.linalg.eigh(matrix)
        vectors = vectors[:, -count:].flip(1)
    basis = (degrees.sum() / degrees).sqrt()[:, None] * vectors
    return basis * torch.where(basis[0] < 0, -1, 1)


def edge_pairing(f, h, p, i, j, centres, rho, mean, block_bytes=None):
    """Pair increments along j ← centres[i], accumulating into output row i."""
    n = len(centres)
    x, y = f.reshape(len(f), -1), h.reshape(len(h), -1)

    def centre(values):
        if not mean:
            return values[centres]
        return values.new_zeros(n, values.shape[1]).index_add(0, i, p[:, None] * values[j])

    a = centre(x)
    b = a if f is h else centre(y)
    result = x.new_zeros(n, x.shape[1], y.shape[1])
    size = max(1, len(p))
    if block_bytes is not None:
        if block_bytes <= 0:
            raise ValueError("block_bytes must be positive")
        size = max(1, block_bytes // (x.element_size() * x.shape[1] * y.shape[1]))
    for start in range(0, len(p), size):
        block = slice(start, start + size)
        r, s = i[block], j[block]
        dx = x[s] - a[r]
        dy = dx if f is h else y[s] - b[r]
        result.index_add_(0, r, (p[block, None] * dx)[:, :, None] * dy[:, None, :])
    result = result / (2 if rho is None else 2 * rho[:, None, None])
    return result.reshape((n,) + f.shape[1:] + h.shape[1:])


def integrated_energy(basis, measure, kernel, neighbours, bandwidths, use_mean_centres):
    """Sum the outer products of increments in one matrix multiplication.

    Flatten the steps of all walks into one edge axis. For step i → j,
    row e of D is φ(j) − cᵢ(φ) and wₑ = μᵢ Pᵢⱼ / (2ρᵢ).
    """
    mass = measure / 2 if bandwidths is None else measure / (2 * bandwidths)
    if kernel.ndim == 2:
        destinations = basis[neighbours]
        centre = kernel[:, None] @ destinations if use_mean_centres else basis[:, None]
        differences = (destinations - centre).flatten(0, 1)
        weights = (mass[:, None] * kernel).flatten()
    else:
        j, i = neighbours
        centre = basis
        if use_mean_centres:
            centre = torch.zeros_like(basis).index_add(0, i, kernel[:, None] * basis[j])
        differences = basis[j] - centre[i]
        weights = mass[i] * kernel
    energy = differences.T @ (weights[:, None] * differences)
    return (energy + energy.T) / 2

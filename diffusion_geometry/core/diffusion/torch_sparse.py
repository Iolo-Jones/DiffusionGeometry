"""Sparse graph primitives with device-resident indices and differentiable values."""

import torch

from diffusion_geometry._array import asarray, indices

from .torch_ops import edge_pairing


def coo(i, j, values, shape):
    return torch.sparse_coo_tensor(
        torch.stack((i, j)), values, shape, check_invariants=False
    ).coalesce()


def row_entries(offsets, rows):
    """Expand selected CSR rows into (output row, position in storage)."""
    starts = offsets[rows]
    lengths = offsets[rows + 1] - starts
    output = torch.arange(len(rows), device=rows.device).repeat_interleave(lengths)
    # Translate offsets in the packed output back to the original rows.
    packed = lengths.cumsum(0) - lengths
    positions = torch.arange(len(output), device=rows.device) + (starts - packed)[output]
    return output, positions


class Transition:
    """Coalesced steps sorted by starting vertex, with a pointer per row."""

    def __init__(self, matrix, adjacency, bandwidths):
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.is_complex():
            raise ValueError("Expected a square real matrix")
        if not matrix.is_floating_point():
            matrix = matrix.float()
        matrix = matrix.to_sparse_coo().coalesce()
        n = matrix.shape[0]
        i, j = matrix.indices()
        w = matrix.values()
        if not (torch.isfinite(w) & (w >= 0)).all():
            raise ValueError("Expected finite nonnegative weights")
        degrees = w.new_zeros(n).index_add(0, i, w)
        if not degrees.isfinite().all():
            raise ValueError("Row sums must be finite")
        if not adjacency and not torch.allclose(degrees, torch.ones_like(degrees), rtol=1e-6):
            raise ValueError("Transition rows must sum to one")
        isolated = torch.where(degrees == 0)[0]
        self.degrees = degrees.masked_fill(degrees == 0, 1)
        p = coo(
            torch.cat((i, isolated)),
            torch.cat((j, isolated)),
            torch.cat((w / self.degrees[i], w.new_ones(len(isolated)))),
            (n, n),
        )
        self.i, self.j = p.indices()
        self.p = p.values()
        self.offsets = torch.searchsorted(self.i, torch.arange(n + 1, device=i.device))
        self.rho = w.new_ones(n) if bandwidths is None else asarray(bandwidths, w)
        if self.rho.shape != (n,) or not (self.rho.isfinite() & (self.rho > 0)).all():
            raise ValueError("Expected a finite positive bandwidth per vertex")

    def rates(self):
        keep = (self.i != self.j) & (self.p > 0)
        i = self.i[keep]
        n = len(self.rho)
        return coo(i, self.j[keep], self.p[keep] / (2 * self.rho[i]), (n, n))

    def select(self, rows):
        n = len(self.rho)
        if rows is None:
            return torch.arange(n, device=self.p.device), self.i, self.j, self.p
        rows = indices(rows, self.p)
        if rows.ndim != 1 or ((rows < 0) | (rows >= n)).any():
            raise ValueError("Invalid vertex indices")
        i, positions = row_entries(self.offsets, rows)
        return rows, i, self.j[positions], self.p[positions]

    def gamma(self, f, h, rows, mean, block_bytes):
        rows, i, j, p = self.select(rows)
        return edge_pairing(
            f, h, p, i, j, rows, self.rho[rows], mean, block_bytes, sorted_rows=True
        )

    def generator(self, f, rows):
        rows, i, j, p = self.select(rows)
        return p.new_zeros(len(rows)).index_add(0, i, p * (f[j] - f[rows[i]])) / self.rho[rows]

    def gamma2(self, f, h, rows):
        all_rows = rows is None
        rows, i, j, p = self.select(rows)
        if all_rows:
            vertices, a, b = None, i, j
        else:
            # Reindex just the vertices needed for the second step.
            vertices, inverse = torch.unique(torch.cat((rows, j)), return_inverse=True)
            a, b = inverse[: len(rows)][i], inverse[len(rows) :]
        lf = self.generator(f, vertices)
        lh = lf if h is f else self.generator(h, vertices)
        gamma = self.gamma(f, h, vertices, False, None)
        df, dh = f[j] - f[rows[i]], h[j] - h[rows[i]]
        change = (gamma[b] - gamma[a]) / self.rho[rows[i]]
        cross = ((lf[b] - lf[a]) * dh + df * (lh[b] - lh[a])) / (2 * self.rho[rows[i]])
        return p.new_zeros(len(rows)).index_add(0, i, p * (change - cross)) / 2

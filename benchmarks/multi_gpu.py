"""
Diffusion geometry on several GPUs, by sharing out its two largest calculations.

The eigensolver multiplies a sparse matrix by a block of vectors hundreds of times. Each
GPU takes some of the rows. Neighbours have similar row numbers, so after a product a GPU
only needs a few rows from the others. The matrices of operators are sums over blocks of
points, so each GPU takes some of the blocks. The rest runs on the first GPU, and the
neighbour search as usual. The package itself is unchanged.
"""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import torch

from diffusion_geometry import DiffusionGeometry
from diffusion_geometry._blocks import row_blocks
from diffusion_geometry.core.diffusion import eigenvectors


def split_rows(matrix, devices):
    """For each device: its rows of a CSR matrix, their range, and the range of columns in them."""
    n, starts, columns = len(matrix), matrix.crow_indices(), matrix.col_indices()
    cuts = [n * i // len(devices) for i in range(len(devices) + 1)]
    parts = []
    for first, last, device in zip(cuts, cuts[1:], devices):
        entries = slice(starts[first].item(), starts[last].item())
        j = columns[entries]
        low, high = j.min().item(), j.max().item() + 1
        rows = torch.sparse_csr_tensor(
            starts[first : last + 1] - entries.start, j - low, matrix.values()[entries],
            (last - first, high - low), check_invariants=False,
        )
        parts.append((rows.to(device), slice(first, last), slice(low, high)))
    return parts


def shared_filter(parts, block, low, degree):
    """The same as chebyshev_filter, for a matrix from split_rows."""
    centre, radius = (low - 1) / 2, (low + 1) / 2

    def within(rows, outer):
        return slice(rows.start - outer.start, rows.stop - outer.start)

    def exchange(blocks):
        """Copy the rows that each device reads from the devices that compute them."""
        for i, (_, _, reads) in enumerate(parts):
            for j, (_, owns, others) in enumerate(parts):
                rows = slice(max(reads.start, owns.start), min(reads.stop, owns.stop))
                if i != j and rows.start < rows.stop:
                    source = blocks[j][within(rows, others)]
                    blocks[i][within(rows, reads)].copy_(source, non_blocking=True)

    def step(target, source, scale, beta):
        """target = scale (A − centre) source + beta target, on the rows of each device."""
        for (matrix, owns, reads), x, y in zip(parts, source, target):
            rows = within(owns, reads)
            y[rows].addmm_(matrix, x, beta=beta, alpha=scale).sub_(x[rows], alpha=scale * centre)
        exchange(target)

    old = [block[reads].to(matrix.device, copy=True) for matrix, _, reads in parts]
    new = [torch.zeros_like(x) for x in old]
    step(new, old, 1 / radius, 0)
    for _ in range(degree - 1):
        step(old, new, 2 / radius, -1)
        old, new = new, old
    for (_, owns, reads), x in zip(parts, new):
        block[owns].copy_(x[within(owns, reads)])
    # When memory is short, torch gives back what we free here, so finish the copies first.
    for matrix, _, _ in parts:
        if matrix.is_cuda:
            torch.cuda.synchronize(matrix.device)
    return block


class MultiGPU(DiffusionGeometry):
    """DiffusionGeometry on all the devices of a list. The first must hold the data."""

    devices = [torch.device("cuda", i) for i in range(torch.cuda.device_count())]

    @classmethod
    def from_knn_kernel(cls, nbr_indices, kernel, immersion_coords, **options):
        parts = []

        def filter_on_all(matrix, block, low, degree):
            if not parts:
                parts.extend(split_rows(matrix, cls.devices))
            return shared_filter(parts, block, low, degree)

        with patch.object(eigenvectors, "chebyshev_filter", filter_on_all):
            dg = super().from_knn_kernel(nbr_indices, kernel, immersion_coords, **options)

        def copy(device):
            arrays = {"function_basis": dg.function_basis, "bandwidths": options["bandwidths"]}
            return DiffusionGeometry.from_knn_kernel(
                nbr_indices.to(device), kernel.to(device), dg.immersion_coords.to(device),
                **{name: array.to(device) for name, array in arrays.items()},
            )

        dg.copies = [dg] + [copy(device) for device in cls.devices[1:]]
        return dg

    def _integrate(self, weak, components):
        width = max(self.n_function_basis, components) ** 2
        blocks = row_blocks(self.n, width, self.measure, limit=1024**3)
        if len(blocks) == 1:
            return super()._integrate(weak, components)

        def run(dg, blocks):
            points = torch.arange(self.n, device=dg.measure.device)
            return sum(weak(dg.cache.at(points[block])) for block in blocks)

        shares = [blocks[i :: len(self.copies)] for i in range(len(self.copies))]
        with ThreadPoolExecutor(len(self.copies)) as pool:
            sums = list(pool.map(run, self.copies, shares))
        return sum(part.to(self.measure.device) for part in sums if torch.is_tensor(part))

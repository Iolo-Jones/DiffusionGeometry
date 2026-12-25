"""Leading eigenvectors of a sparse symmetric kernel in torch, on any device."""

import math
import warnings

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import reverse_cuthill_mckee

from diffusion_geometry._array import eigh, indices, to_numpy


def chebyshev_filter(matrix, block, low, degree):
    """
    Apply the Chebyshev polynomial T_m of the given degree m to a symmetric matrix A,
    and return T_m(ℓ(A)) X for a block X, where ℓ maps [-1, low] to [-1, 1].

    T_m stays within [-1, 1] on that interval and grows quickly outside it, so this
    amplifies the eigenvectors of A with eigenvalues above low. The recurrence
    T_{j+1}(x) = 2x T_j(x) − T_{j−1}(x) needs m products with A and no other matrix.
    Each product uses the last, so they must run in order, but torch shares every
    one between its threads or runs it on the GPU. They overwrite X, because getting
    memory for a new block in every step can take longer than the product.
    """
    centre, radius = (low - 1) / 2, (low + 1) / 2
    previous, block = block, (matrix @ block - centre * block) / radius
    for _ in range(degree - 1):
        previous.addmm_(matrix, block, beta=-1, alpha=2 / radius)
        previous.sub_(block, alpha=2 * centre / radius)
        previous, block = block, previous
    return block


def leading_eigenvectors(matrix, count, max_iterations=100):
    """
    Eigenvectors of the largest eigenvalues of a sparse symmetric matrix
    with spectrum in [-1, 1], largest first.

    This is subspace iteration with a Chebyshev filter. Each step amplifies the leading
    modes in a block of vectors, and diagonalises the matrix on the span of the block.
    The smallest eigenvalue found there becomes the next low.
    """
    n, eps = len(matrix), torch.finfo(matrix.dtype).eps
    # Spare vectors separate the last wanted mode from the unwanted ones.
    width = min(n, count + max(8, count // 2))
    # Start from a fixed block, so the same data gives the same basis.
    generator = torch.Generator(device=matrix.device).manual_seed(0)
    block = torch.randn(n, width, generator=generator, dtype=matrix.dtype, device=matrix.device)
    low, error = 0.0, math.inf
    for _ in range(max_iterations):
        # Amplify eigenvalue 1 by T_m(ℓ(1)) = 3000, which keeps the block well conditioned.
        degree = max(2, int(math.acosh(3000) / math.acosh((3 - low) / (1 + low))))
        block = chebyshev_filter(matrix, block, low, degree)
        image = matrix @ block
        # Solve XᵀAX v = λ XᵀX v. The eigenvalues are within about 100/n of each other,
        # and float32 sums over a million points are not accurate enough to separate them.
        gram, weak = (block.double().T @ factor.double() for factor in (block, image))
        whiten = torch.linalg.inv(torch.linalg.cholesky(gram))
        values, rotation = eigh(whiten @ weak @ whiten.T)
        rotation = (whiten.T @ rotation).to(block.dtype)
        block, image = block @ rotation, image @ rotation
        residuals = torch.linalg.vector_norm(image - values.to(block.dtype) * block, dim=0)
        previous_error, error = error, residuals[-count:].max().item()
        # Rounding errors depend on the machine, so stop when a small error stalls.
        stalled = previous_error / 2 < error < eps**0.5
        if error <= 20 * eps or stalled:
            break
        # A block full of eigenvalues near 1 would need polynomials of enormous degree.
        low = min(values[0].item(), 1 - 1e-5)
    else:
        warnings.warn("The eigenfunction basis did not fully converge.")
    return block[:, -count:].flip(1)


def kernel_eigenvectors(kernel, degrees, count):
    """The first eigenvectors of D⁻¹ᐟ² K D⁻¹ᐟ², from the largest eigenvalue down."""
    scale = degrees.rsqrt()
    # The iterative solver has no backward pass. Use a supplied trial basis
    # for large training runs.
    if len(degrees) < 3 * count or kernel.requires_grad:
        matrix = scale[:, None] * kernel.to_dense() * scale
        return torch.linalg.eigh(matrix).eigenvectors[:, -count:].flip(1)

    i, j = kernel.indices()
    values = kernel.values() * scale[i] * scale[j]
    graph = sparse.csr_matrix((to_numpy(values), (to_numpy(i), to_numpy(j))), kernel.shape)
    # Renumber the vertices so that neighbours have similar numbers. Products then
    # read nearby rows from the cache, and are about twice as fast.
    order = reverse_cuthill_mckee(graph, symmetric_mode=True)
    graph = graph[order][:, order]
    matrix = torch.sparse_csr_tensor(
        *map(torch.from_numpy, (graph.indptr, graph.indices, graph.data)),
        graph.shape, device=scale.device, check_invariants=False,
    )
    return leading_eigenvectors(matrix, count)[indices(np.argsort(order), i)]

"""Small differences between NumPy and torch. Import torch only for tensor inputs."""

import math
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, reduce

import numpy as np
import opt_einsum
from scipy import sparse
from threadpoolctl import ThreadpoolController


def is_torch(x):
    """Whether x is a torch tensor, without importing torch."""
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(x, torch.Tensor)


def namespace(x):
    """The module, torch or numpy, whose functions act on x."""
    return sys.modules["torch"] if is_torch(x) else np


def asarray(x, like=None):
    """Keep autograd history and place external values beside the reference."""
    if is_torch(like):
        import torch

        dtype = like.dtype.to_complex() if is_complex(x) else like.dtype
        return torch.as_tensor(x, device=like.device, dtype=dtype)
    if is_torch(x):
        if like is not None:
            raise TypeError("Construct the geometry with torch tensors first.")
        return x
    x = np.asarray(x)
    if like is not None and x.dtype.kind in "biu":
        # Differences of unsigned integers would wrap around.
        return x.astype(np.result_type(like, np.float32))
    return x


def indices(x, like):
    """Move integer lookup tables to the data device."""
    if is_torch(like):
        import torch

        if isinstance(x, np.ndarray) and not x.flags.writeable:
            x = x.copy()
        result = torch.as_tensor(x, device=like.device)
        if result.numel() and result.dtype not in (torch.int32, torch.int64):
            raise TypeError("Expected integer indices.")
        return result.long()
    x = np.asarray(x)
    if not x.size:
        return x.astype(np.intp)
    if x.dtype.kind not in "iu":
        raise TypeError("Expected integer indices.")
    return x


def to_numpy(x):
    """The values of x as a NumPy array, without gradients."""
    return x.detach().cpu().numpy() if is_torch(x) else np.asarray(x)


def on_cpu(function, matrix, **options):
    """
    Apply a function from linalg to one matrix, on the CPU if it is small.

    LAPACK decomposes matrices of up to about 500 rows several times faster than
    a GPU. Gradients follow the transfers.
    """
    if not (is_torch(matrix) and matrix.is_cuda and len(matrix) <= 512):
        return function(matrix, **options)
    result = function(matrix.cpu(), **options)
    if is_torch(result):
        return result.to(matrix.device)
    return tuple(part.to(matrix.device) for part in result)


def eigh(matrix):
    """Eigenvalues in increasing order and eigenvectors of a Hermitian matrix."""
    return on_cpu(namespace(matrix).linalg.eigh, matrix)


def pinv(gram, cutoff):
    """Pseudo-inverse of a positive semidefinite matrix, dropping eigenvalues up to cutoff."""
    if is_torch(gram):
        # Differentiable even where the eigenvectors are not unique.
        inverse = namespace(gram).linalg.pinv
        return on_cpu(inverse, gram, atol=cutoff, rtol=0.0, hermitian=True)
    values, vectors = np.linalg.eigh(gram)
    keep = values > cutoff
    return (vectors[:, keep] / values[keep]) @ vectors[:, keep].conj().T


def eye(n, like):
    """Identity matrix with the dtype and device of like."""
    if is_torch(like):
        return namespace(like).eye(n, device=like.device, dtype=like.dtype)
    return np.eye(n, dtype=like.dtype)


def sqrt_nonnegative(x):
    """Square root of x, sending small negative rounding errors to zero."""
    if is_torch(x):
        return x.clamp_min(0).sqrt()
    return np.sqrt(np.maximum(x, 0))


def _same_dtype(arrays):
    """Promote torch tensors to one dtype, as NumPy does by itself."""
    if not is_torch(arrays[0]):
        return arrays
    dtype = reduce(namespace(arrays[0]).promote_types, (x.dtype for x in arrays))
    return [x.to(dtype) for x in arrays]


def matmul(a, b):
    """a @ b, where one factor may be real and the other complex."""
    a, b = _same_dtype((a, b))
    return a @ b


def contract(equation, *factors):
    """opt_einsum.contract, where some factors may be real and others complex."""
    return opt_einsum.contract(equation, *_same_dtype(factors))


def index_sum(values, index, n):
    """Sum the rows of values into n rows: out[i] = Σ values[e] over index[e] = i."""
    if is_torch(values):
        return zeros((n,) + values.shape[1:], values).index_add(0, index, values)
    # Row i of the matrix has a one for each e with index[e] = i.
    members = sparse.csr_matrix(
        (np.ones(len(index), values.dtype), (index, np.arange(len(index)))), (n, len(index))
    )
    columns = values.reshape(len(index), math.prod(values.shape[1:]))
    return (members @ columns).reshape((n,) + values.shape[1:])


def row_blocks(n, width, like, limit=0):
    """
    Slices covering n rows, each needing temporaries of width entries.

    By default the largest temporary in a block fits a CPU core's cache (2 MiB),
    or keeps a GPU busy without filling its memory (64 MiB). A larger limit in
    bytes gives larger blocks. Results do not depend on the split, except for rounding.
    """
    limit = max(limit, (64 if is_torch(like) and like.is_cuda else 2) * 1024**2)
    size = max(1, limit // max(1, width * itemsize(like)))
    # Without rows there is one empty block, so that a sum over blocks keeps its shape.
    return [slice(start, min(start + size, n)) for start in range(0, max(n, 1), size)]


@lru_cache(maxsize=1)
def _blas():
    """The BLAS libraries in use, with their thread counts. Finding them takes 20 ms."""
    return ThreadpoolController().select(user_api="blas")


# Overlapping limits from two threads could restore the wrong number.
_blas_lock = threading.RLock()


def blas_threads():
    """Number of threads that NumPy uses for a matrix product."""
    return max((lib.num_threads for lib in _blas().lib_controllers), default=1)


def map_blocks(function, n, width, like):
    """
    Yield function(rows) for each slice of row_blocks(n, width, like), in order.

    NumPy multiplies a stack of small matrices on a single core. We therefore share
    its blocks between as many threads as BLAS would use (see OMP_NUM_THREADS),
    with BLAS itself held to one. Torch already spreads each block over its threads.
    """
    blocks = row_blocks(n, width, like)
    threads = 1 if len(blocks) <= 1 or is_torch(like) else blas_threads()
    if threads == 1:
        yield from map(function, blocks)
        return
    with _blas_lock, _blas().limit(limits=1), ThreadPoolExecutor(threads) as pool:
        yield from pool.map(function, blocks)


def map_rows(function, n, width, like):
    """
    Evaluate function(rows) on slices covering n rows and join the results.

    Row p of function(rows) must only concern the p-th of those rows, so the answer
    is the same as function(slice(0, n)) but needs less memory for temporaries.
    """
    if len(row_blocks(n, width, like)) <= 1:
        return function(slice(0, n))
    if is_torch(like):
        return namespace(like).cat(list(map_blocks(function, n, width, like)))

    # An empty slice reveals the shape and dtype. The threads then write straight
    # into the output, which avoids a second copy of it.
    empty = function(slice(0, 0))
    out = np.empty((n,) + empty.shape[1:], dtype=empty.dtype)

    def fill(rows):
        out[rows] = function(rows)

    for _ in map_blocks(fill, n, width, like):
        pass
    return out


def integrate(equation, *factors):
    """
    The contraction ∫ ... dμ, whose factors all have the points p as first axis.

    Equivalent to contract(equation, *factors). Summing over blocks of points
    keeps the intermediate products small and shares them between CPU threads.
    """
    widths = [math.prod(factor.shape[1:]) for factor in factors]
    # Contractions leave the widest factor until last, in a matrix product.
    width = math.prod(widths) // max(1, *widths)
    n, like = len(factors[0]), factors[0]

    def integral(rows):
        return contract(equation, *(factor[rows] for factor in factors))

    terms, output = equation.split("->")
    sizes = {i: size for term, factor in zip(terms.split(","), factors)
             for i, size in zip(term, factor.shape)}
    output_bytes = math.prod(sizes[i] for i in output) * itemsize(like)
    if output_bytes > 2 * 1024**2:
        # Every block returns a whole output. When that is large, use fewer blocks
        # one at a time, and leave the threads to BLAS.
        return sum(map(integral, row_blocks(n, width, like, limit=output_bytes)))
    return sum(map_blocks(integral, n, width, like))


def itemsize(x):
    """Bytes per entry of x."""
    return x.element_size() if is_torch(x) else x.itemsize


def arange(n, like):
    """0, 1, …, n − 1 as indices on the device of like."""
    if is_torch(like):
        return namespace(like).arange(n, device=like.device)
    return np.arange(n)


def ones(shape, like):
    """Array of ones with the dtype and device of like."""
    return like.new_ones(shape) if is_torch(like) else np.ones(shape, dtype=like.dtype)


def zeros(shape, like):
    """Array of zeros with the dtype and device of like."""
    return like.new_zeros(shape) if is_torch(like) else np.zeros(shape, dtype=like.dtype)


def repeat(x, counts):
    """Repeat each row x[i] counts[i] times (or counts times if an int)."""
    if is_torch(x):
        return x.repeat_interleave(counts, dim=0)
    return np.repeat(x, counts, axis=0)


def sort_rows(x):
    """Sort each row of a matrix."""
    return x.sort(1).values if is_torch(x) else np.sort(x, axis=1)


def sparse_matrix(rows, cols, values, shape):
    """
    Sparse matrix with entries values[e] at (rows[e], cols[e]), summing repeats.

    Returns SciPy CSR for NumPy input and a coalesced torch COO tensor otherwise.
    """
    if is_torch(values):
        stacked = namespace(values).stack((rows, cols))
        matrix = namespace(values).sparse_coo_tensor(stacked, values, shape, check_invariants=False)
        return matrix.coalesce()
    return sparse.csr_matrix((values, (rows, cols)), shape=shape)


def sparse_entries(matrix):
    """
    Rows, columns and values of a sparse matrix, sorted by row then column.

    Repeated entries are summed. Integer values become floating point first,
    so the sums cannot overflow.
    """
    if is_torch(matrix):
        if not (matrix.is_floating_point() or matrix.is_complex()):
            matrix = matrix.float()
        matrix = matrix.to_sparse_coo().coalesce()
        rows, cols = matrix.indices()
        return rows, cols, matrix.values()
    if matrix.dtype.kind in "biu":
        matrix = matrix.astype(float)
    # Copy, because summing repeats would otherwise edit the caller's matrix.
    matrix = sparse.csr_matrix(matrix, copy=True)
    matrix.sum_duplicates()
    coo = matrix.tocoo()
    return coo.row.astype(np.intp), coo.col.astype(np.intp), coo.data


def find_sorted(keys, query):
    """Positions of query in the sorted array keys, or None if any is missing."""
    if not len(keys):
        return None if len(query) else query
    position = namespace(keys).searchsorted(keys, query)
    found = keys[position.clip(0, len(keys) - 1)] == query
    return position if found.all() else None


def is_complex(x):
    """Whether x has a complex dtype."""
    return x.is_complex() if is_torch(x) else np.iscomplexobj(x)

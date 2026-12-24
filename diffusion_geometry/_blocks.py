"""Calculations over blocks of points, which save memory and share the work between threads."""

import math
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from threadpoolctl import ThreadpoolController

from ._array import contract, is_torch, namespace


def itemsize(x):
    """Bytes per entry of x."""
    return x.element_size() if is_torch(x) else x.itemsize


def row_blocks(n, width, like, limit=0):
    """
    Slices covering n rows, each needing temporaries of width entries.

    By default the largest temporary in a block fits a CPU core's cache (2 MiB),
    or keeps a GPU busy without filling its memory (64 MiB). Torch shares each block
    between its threads, which need half a MiB each to repay the cost of starting. A
    larger limit in bytes gives larger blocks. Results do not depend on the split,
    except for rounding.
    """
    mebibytes = 2
    if is_torch(like):
        mebibytes = 64 if like.is_cuda else max(2, namespace(like).get_num_threads() // 2)
    limit = max(limit, mebibytes * 1024**2)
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


def map_blocks(function, n, width, like, limit=0):
    """
    Yield function(rows) for each slice of row_blocks(n, width, like, limit), in order.

    NumPy multiplies a stack of small matrices on a single core. We therefore share
    its blocks between as many threads as BLAS would use (see OMP_NUM_THREADS),
    with BLAS itself held to one. Torch already spreads each block over its threads.
    """
    blocks = row_blocks(n, width, like, limit)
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

    # Every block returns a whole output, so its temporaries can be as large.
    limit = math.prod(integral(slice(0, 0)).shape) * itemsize(like)
    if len(row_blocks(n, width, like, limit)) < blas_threads():
        # A few large blocks would leave threads idle, so BLAS shares out each one.
        return sum(map(integral, row_blocks(n, width, like, limit)))
    return sum(map_blocks(integral, n, width, like, limit))

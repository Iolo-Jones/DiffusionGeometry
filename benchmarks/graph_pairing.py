"""Run python -m benchmarks.graph_pairing to compare graph pairing paths."""

from time import perf_counter
import tracemalloc

import numpy as np
from scipy import sparse
from diffusion_geometry import SparseWalk
from diffusion_geometry.core import carre_du_champ_graph


def measure(label, function):
    times = []
    for _ in range(3):
        tracemalloc.start()
        start = perf_counter()
        result = function()
        times.append(perf_counter() - start)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    print(f"{label:16} {np.median(times)*1000:8.3f} ms  {peak/2**20:8.3f} MiB")
    return result


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n, degree = 4000, 8
    i = np.repeat(np.arange(n), degree)
    j = rng.integers(0, n, size=i.size)
    weight = np.full(i.size, 1 / degree)
    matrix = sparse.coo_matrix((weight, (i, j)), shape=(n, n))
    f = rng.normal(size=(n, 16))
    edges = np.stack((j, i))
    walk = measure("construct", lambda: SparseWalk(matrix))
    few = measure("10 rows", lambda: walk.gamma(f, f, rows=range(10)))
    all_rows = measure("all rows", lambda: walk.gamma(f, f))
    edge_result = measure("edge list", lambda: carre_du_champ_graph(
        f, f, weight, edges, use_mean_centres=False
    ))
    np.testing.assert_allclose(few, all_rows[:10])
    np.testing.assert_allclose(all_rows, edge_result, atol=1e-12)

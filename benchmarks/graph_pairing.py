"""Run python -m benchmarks.graph_pairing to compare graph pairing paths."""

from time import perf_counter
import tracemalloc

import numpy as np
from scipy import sparse
from diffusion_geometry import SparseWalk
from diffusion_geometry.core import carre_du_champ_graph


def measure(label, function):
    times = []
    for _ in range(7):
        start = perf_counter()
        result = function()
        times.append(perf_counter() - start)
    tracemalloc.start()
    function()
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
    for values in (f[:, 0], f):
        print("Input shape", values.shape)
        few = measure("10 rows", lambda: walk.gamma(values, values, rows=range(10)))
        all_rows = measure("all rows", lambda: walk.gamma(values, values))
        np.testing.assert_allclose(few, all_rows[:10])
        for budget in (256 * 1024, 1024**2, 4 * 1024**2, 16 * 1024**2, None):
            label = "one pass" if budget is None else f"{budget / 2**20:g} MiB"
            result = measure(label, lambda: carre_du_champ_graph(
                values, values, weight, edges, use_mean_centres=False, block_bytes=budget
            ))
            np.testing.assert_allclose(all_rows, result, atol=1e-12)

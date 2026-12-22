import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from diffusion_geometry._array import _blas, map_blocks, map_rows
from diffusion_geometry.core.diffusion.carre_du_champ import carre_du_champ_knn

WIDTH = 2 * 1024**2 // 8 // 100  # 100 rows of float64 fill a block


@pytest.mark.parametrize("n", [0, 1, 100, 1234])
@pytest.mark.parametrize("threads", [1, 4])
def test_map_rows_equals_one_evaluation(n, threads):
    x = np.random.default_rng(0).normal(size=(n, 3, 2))
    with threadpool_limits(threads, user_api="blas"):
        result = map_rows(lambda rows: x[rows] ** 2, n, WIDTH, x)
    np.testing.assert_array_equal(result, x**2)


def test_map_blocks_keeps_order_and_restores_blas_threads():
    before = [lib.num_threads for lib in _blas().lib_controllers]
    starts = list(map_blocks(lambda rows: rows.start, 1234, WIDTH, np.zeros(1)))
    assert starts == list(range(0, 1234, 100))
    assert [lib.num_threads for lib in _blas().lib_controllers] == before


def test_map_rows_passes_errors_on():
    def fail(rows):
        if rows.stop:
            raise ZeroDivisionError
        return np.ones(0)

    with pytest.raises(ZeroDivisionError):
        map_rows(fail, 1234, WIDTH, np.zeros(1))


def test_threads_do_not_change_gamma():
    n, k = 3000, 16
    rng = np.random.default_rng(1)
    f, neighbours = rng.normal(size=(n, 20)), rng.integers(0, n, (n, k))
    kernel = np.full((n, k), 1 / k)
    results = []
    for threads in (1, 4):
        with threadpool_limits(threads, user_api="blas"):
            results.append(carre_du_champ_knn(f, f, kernel, neighbours))
    np.testing.assert_allclose(*results, rtol=1e-12, atol=1e-15)

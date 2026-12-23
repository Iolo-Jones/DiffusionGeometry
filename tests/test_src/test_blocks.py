import numpy as np
import pytest
from opt_einsum import contract
from threadpoolctl import threadpool_limits

from diffusion_geometry import DiffusionGeometry
from diffusion_geometry._array import _blas, integrate, map_blocks, map_rows
from diffusion_geometry.core.diffusion.carre_du_champ import carre_du_champ_knn
from diffusion_geometry.core.diffusion.diffusion_process import knn_graph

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


def test_integrate_equals_one_contraction():
    rng = np.random.default_rng(2)
    factors = [rng.normal(size=(3000,) + shape) for shape in [(), (20,), (3, 20), (3, 3)]]
    equation = "p,pi,paj,pbc->iajbc"
    np.testing.assert_allclose(integrate(equation, *factors), contract(equation, *factors))


@pytest.mark.parametrize("dim", [2, 8, 9, 20])
def test_nearest_neighbours_in_low_and_high_dimension(dim):
    x = np.random.default_rng(3).normal(size=(300, dim))
    distances, neighbours = knn_graph(x, 10)
    table = np.linalg.norm(x[:, None] - x, axis=-1)
    np.testing.assert_allclose(distances, np.sort(table)[:, :10], atol=1e-6)
    np.testing.assert_allclose(np.take_along_axis(table, neighbours, 1), distances, atol=1e-6)
    with pytest.raises(ValueError):
        knn_graph(x[:9], 10)


@pytest.mark.parametrize("spread", [0.05, 1e-6])
def test_eigenbasis_finds_every_component(spread):
    # Far apart clusters, each with a mode of zero energy.
    rng = np.random.default_rng(4)
    x = np.repeat(np.arange(20.0), 100)[:, None] + spread * rng.normal(size=(2000, 2))
    dg = DiffusionGeometry.from_point_cloud(x, knn_kernel=12, n_function_basis=30)
    centres = np.repeat(np.eye(20), 100, axis=0)
    projection = dg.function_basis @ np.linalg.lstsq(dg.function_basis, centres, rcond=None)[0]
    np.testing.assert_allclose(projection, centres, atol=1e-6)


def test_neighbours_do_not_depend_on_the_origin():
    x = np.random.default_rng(5).normal(size=(500, 20))
    near, far = knn_graph(x, 10), knn_graph(x + 1e6, 10)
    np.testing.assert_array_equal(near[1], far[1])
    np.testing.assert_allclose(near[0], far[0], atol=1e-5)


def test_integer_basis_equals_float_basis():
    basis = np.random.default_rng(6).integers(0, 9, size=(20, 3)).astype(np.uint8)
    edges = np.stack((np.arange(20), (np.arange(20) + 1) % 20))
    weak = [
        DiffusionGeometry.from_edges(edges, function_basis=u).laplacian(0).weak
        for u in (basis, basis.astype(float))
    ]
    np.testing.assert_allclose(*weak)


@pytest.mark.parametrize("scale", [1e-3, 1e3])
def test_automatic_bandwidth_has_no_units(scale):
    x = np.random.default_rng(7).normal(size=(400, 2))
    basis = np.column_stack((np.ones(400), x))
    values, scaled = [
        DiffusionGeometry.from_point_cloud(c * x, function_basis=basis)
        .laplacian(0).spectrum(eigvals_only=True)
        for c in (1, scale)
    ]
    np.testing.assert_allclose(scaled * scale**2, values, atol=1e-9)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("graph", [False, True])
def test_streamed_operators_equal_stored_ones(monkeypatch, backend, graph):
    from diffusion_geometry.core.geometry import diffusion_geometry as module

    x = np.random.default_rng(8).normal(size=(200, 3))
    edges = np.stack((np.arange(200), (np.arange(200) + 1) % 200))
    edges = np.hstack((edges, edges[::-1]))
    if backend == "torch":
        torch = pytest.importorskip("torch")
        x, edges = torch.as_tensor(x), torch.as_tensor(edges)

    def geometry():
        if graph:
            return DiffusionGeometry.from_edges(edges, immersion_coords=x, function_basis=x)
        return DiffusionGeometry.from_point_cloud(x, knn_kernel=12, function_basis=x)

    def matrices(dg):
        spaces = [dg.form_space(2), dg.vector_field_space, dg.tensor02_space, dg.tensor02sym_space]
        return [dg.laplacian(k).weak for k in range(4)] + [space.gram for space in spaces]

    stored = matrices(geometry())
    blocks = [slice(0, 70), slice(70, 140), slice(140, 200)]
    monkeypatch.setattr(module, "row_blocks", lambda *args, **options: blocks)
    dg = geometry()
    for a, b in zip(matrices(dg), stored):
        np.testing.assert_allclose(a, b, atol=1e-12)
    assert "gamma_functions" not in vars(dg.cache)


@pytest.mark.parametrize("k", [0, 1, 2])
def test_integrals_add_up_over_shards_of_the_points(k):
    x = np.random.default_rng(9).normal(size=(300, 3))
    shard = np.arange(300) % 3
    options = dict(knn_kernel=12, function_basis=x)

    def weak(measure):
        dg = DiffusionGeometry.from_point_cloud(x, measure=measure, **options)
        return dg.up_laplacian(k).weak, dg.form_space(k).gram

    whole = weak("uniform")
    parts = [weak((shard == s) / 300) for s in range(3)]
    for total, *pieces in zip(whole, *parts):
        np.testing.assert_allclose(sum(pieces), total, atol=1e-12)


def test_integrate_with_a_large_output():
    # The output of 90,000 entries outgrows a block, so fewer blocks are used.
    x = np.random.default_rng(10).normal(size=(500, 300))
    np.testing.assert_allclose(integrate("pi,pj->ij", x, x), x.T @ x)
    y = x.reshape(500, 20, 15)
    np.testing.assert_allclose(
        integrate("pia,pjb->iajb", y, y), contract("pia,pjb->iajb", y, y), atol=1e-10
    )


def test_principal_coordinates_of_a_plane():
    # Tilt a plane into eight dimensions. Two coordinates describe it completely.
    rng = np.random.default_rng(11)
    plane = rng.normal(size=(300, 2)) * [2, 1]
    tilt = np.linalg.qr(rng.normal(size=(8, 2)))[0]
    options = dict(knn_kernel=12, function_basis=plane)
    flat = DiffusionGeometry.from_point_cloud(plane, **options)
    tilted = DiffusionGeometry.from_point_cloud(plane @ tilt.T, n_coordinates=2, **options)
    for k in range(3):
        np.testing.assert_allclose(
            tilted.laplacian(k).spectrum(eigvals_only=True),
            flat.laplacian(k).spectrum(eigvals_only=True),
            atol=1e-8,
        )

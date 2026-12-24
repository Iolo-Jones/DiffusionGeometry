"""Integration weights are independent of the transition probabilities."""
import numpy as np
import pytest
from scipy import sparse

from diffusion_geometry import DiffusionGeometry
from diffusion_geometry.core.diffusion.regularise import bandlimit_projection


@pytest.mark.parametrize("kind", [
    "point_cloud", "knn_graph", "knn_kernel", "graph_kernel", "sparse_matrix", "edges",
])
def test_measure_options(kind):
    x = np.array([[0.], [1.], [3.]])
    p = np.array([[0, 1, 0], [.5, 0, .5], [0, 1, 0]])
    i, j = np.nonzero(p)
    edges = np.vstack((j, i))
    neighbours = np.tile(np.arange(3), (3, 1))
    inputs = {
        "point_cloud": dict(data_matrix=x, knn_kernel=3, fixed_bandwidth=2),
        "knn_graph": dict(nbr_indices=neighbours, nbr_distances=abs(x - x.T),
                          fixed_bandwidth=2, immersion_coords=x),
        "knn_kernel": dict(nbr_indices=neighbours, kernel=p, immersion_coords=x),
        "graph_kernel": dict(edge_index=edges, kernel=p[i, j], immersion_coords=x),
        "sparse_matrix": dict(sparse_matrix=sparse.csr_matrix(p), immersion_coords=x),
        "edges": dict(edge_index=edges),
    }

    def build(**kwargs):
        constructor = getattr(DiffusionGeometry, "from_" + kind)
        return constructor(**inputs[kind], function_basis=np.eye(3), **kwargs)

    default = build()
    custom = build(measure=[1, 4, 5])
    weighted = build(measure="degree" if kind == "edges" else "kernel")
    np.testing.assert_allclose(default.measure, np.full(3, 1/3))
    np.testing.assert_array_equal(custom.measure, [1, 4, 5])
    if kind == "edges":
        expected = [1, 2, 1]
    elif kind in ("graph_kernel", "sparse_matrix"):
        expected = p.sum(axis=0) / p.sum()
    else:
        # The kNN kernel weights are the degrees of the symmetrised transition.
        args = default.triple._cdc.keywords
        transition = np.zeros_like(p)
        transition[np.arange(3)[:, None], args["nbr_indices"]] = args["diffusion_kernel"]
        expected = (transition + transition.T).sum(axis=1) / 6
    np.testing.assert_allclose(weighted.measure, expected)
    for graph in (weighted, custom):
        np.testing.assert_allclose(graph.triple.cdc(x, x), default.triple.cdc(x, x))


@pytest.mark.parametrize("measure", ["bad", [1], [1, -1], [np.nan, 0], [1, np.inf], [1j, 1]])
def test_invalid_measure(measure):
    with pytest.raises(ValueError, match="measure"):
        DiffusionGeometry.from_edges([[0, 1], [1, 0]], measure=measure)


@pytest.mark.parametrize("scale", [1, 1e-10])
def test_bandlimit_is_weighted_projection_even_with_redundant_trials(scale):
    w = scale * np.array([1., 2., 4.])
    u = np.array([[1., 0., 0.], [1., 1., 2.], [1., 2., 4.]])
    project = bandlimit_projection(u, w)
    projection = project(np.eye(3))
    np.testing.assert_allclose(projection @ projection, projection, atol=1e-12)
    np.testing.assert_allclose(projection @ u, u, atol=1e-12)
    np.testing.assert_allclose(w[:, None] * projection, projection.T * w)
    np.testing.assert_allclose(projection @ np.ones(3), 1)
    data = np.arange(12.).reshape(3, 2, 2)
    np.testing.assert_allclose(project(data).reshape(3, 4), projection @ data.reshape(3, 4), atol=1e-12)


def test_constructor_bandlimit_uses_selected_weights():
    x = np.array([[0.], [1.], [3.]])
    u = np.column_stack((np.ones(3), np.arange(3.)))
    dg = DiffusionGeometry.from_point_cloud(
        x, knn_kernel=3, fixed_bandwidth=2, measure=[1, 2, 1], function_basis=u,
        regularisation_method="bandlimit",
    )
    residual = x - dg.immersion_coords
    np.testing.assert_allclose(u.T @ (dg.measure[:, None] * residual), 0, atol=1e-12)
    np.testing.assert_allclose(dg.triple.regularise(dg.immersion_coords), dg.immersion_coords)
    q = dg.function_space.orthonormal_basis
    np.testing.assert_allclose(q.T @ dg.function_space.gram @ q, np.eye(2), atol=1e-12)


def test_nearly_orthonormal_trials_still_solve_the_weighted_system():
    dg = DiffusionGeometry.from_edges([[0, 1], [1, 0]], measure=[1., 1.000001])
    values = np.ones(2)
    fitted = dg.function(values).to_pointwise_basis()
    np.testing.assert_allclose(fitted, values, rtol=1e-12)


@pytest.mark.parametrize("dtype", [bool, np.uint8, float])
def test_kernel_measure_of_small_integer_weights(dtype):
    star = np.zeros((300, 300), dtype=dtype)
    star[0, 1:] = star[1:, 0] = 1
    dg = DiffusionGeometry.from_sparse_matrix(
        sparse.csr_matrix(star), np.arange(300.0)[:, None], measure="kernel",
        function_basis=np.ones((300, 1)),
    )
    np.testing.assert_allclose(dg.measure[0], 0.5)

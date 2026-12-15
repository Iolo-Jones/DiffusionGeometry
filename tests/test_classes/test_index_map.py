import numpy as np
import pytest

from diffusion_geometry import DiffusionGeometry
from diffusion_geometry.maps import IndexMap


def geometry(*weights):
    n = len(weights)
    points = np.arange(n)
    return DiffusionGeometry.from_graph_kernel(
        edge_index=np.stack([points, points]),
        kernel=np.ones(n),
        immersion_coords=points[:, None],
        measure=np.asarray(weights, dtype=float),
    )


def test_many_to_one():
    source = geometry(1 / 3, 1 / 3, 1 / 3)
    target = geometry(0.5, 0.5)
    indices = np.array([0, 0, 1])
    mapping = IndexMap(source, target, indices)
    indices[:] = 1

    np.testing.assert_array_equal(mapping.pullback_values([4, 7]), [4, 4, 7])
    np.testing.assert_allclose(mapping.pushforward_measure(), [2 / 3, 1 / 3])
    assert mapping.compression_bound() == pytest.approx(4 / 3)
    np.testing.assert_allclose(mapping.fibre_average([1, 5, 9]), [3, 9])
    np.testing.assert_allclose(mapping.pushforward_values([1, 5, 9]), [4, 6])


def test_weighted_adjoint_and_empty_fibre_with_trailing_axes():
    source = geometry(1, 2, 4)
    target = geometry(3, 5, 6, 8)
    mapping = IndexMap(source, target, [2, 0, 2])
    f = np.arange(16).reshape(4, 2, 2)
    g = np.arange(12).reshape(3, 2, 2) + 1j

    lhs = np.vdot(mapping.pullback_values(f), source.measure[:, None, None] * g)
    rhs = np.vdot(f, target.measure[:, None, None] * mapping.pushforward_values(g))
    np.testing.assert_allclose(lhs, rhs)
    np.testing.assert_allclose(mapping.pushforward_measure(), [2, 0, 5, 0])
    averages = mapping.fibre_average(g)
    np.testing.assert_allclose(averages[2], (g[0] + 4 * g[2]) / 5)
    np.testing.assert_array_equal(averages[[1, 3]], 0)
    np.testing.assert_array_equal(mapping.pushforward_values(g)[[1, 3]], 0)


def test_pullback_composition():
    x, y, z = geometry(1, 1), geometry(1, 1, 1), geometry(1, 1, 1)
    inclusion = IndexMap(x, y, [0, 2])
    permutation = IndexMap(y, z, [1, 2, 0])
    composite = IndexMap(x, z, permutation.indices[inclusion.indices])
    f = np.arange(6).reshape(3, 2)
    np.testing.assert_array_equal(
        composite.pullback_values(f), inclusion.pullback_values(permutation.pullback_values(f))
    )
    np.testing.assert_array_equal(IndexMap(z, z, [0, 1, 2]).pullback_values(f), f)


def test_null_target_point():
    source = geometry(1, 1)
    target = geometry(0, 1)
    mapping = IndexMap(source, target, [0, 1])
    np.testing.assert_array_equal(mapping.pullback_values([2, 3]), [2, 3])
    assert mapping.compression_bound() == np.inf
    with pytest.raises(ValueError, match="zero"):
        mapping.pushforward_values([1, 1])

    avoiding = IndexMap(source, target, [1, 1])
    assert avoiding.compression_bound() == 2
    np.testing.assert_array_equal(avoiding.pushforward_values([2, 3]), [0, 5])


@pytest.mark.parametrize(
    "indices", [[0], [[0, 1]], [-1, 0], [1, 2], np.array([2**64 - 1, 0], dtype=np.uint64)]
)
def test_invalid_indices(indices):
    x = geometry(1, 1)
    with pytest.raises(ValueError):
        IndexMap(x, x, indices)


@pytest.mark.parametrize("indices", [[0.0, 1.0], [True, False], [True, 1]])
def test_index_type(indices):
    x = geometry(1, 1)
    with pytest.raises(TypeError):
        IndexMap(x, x, indices)


def test_value_shape():
    mapping = IndexMap(geometry(1, 1), geometry(1), [0, 0])
    with pytest.raises(ValueError):
        mapping.pullback_values([2, 3])
    with pytest.raises(ValueError):
        mapping.pushforward_values(1)
    with pytest.raises(ValueError):
        mapping.fibre_average([1])


@pytest.mark.parametrize("weight", [-1, np.inf, np.nan])
def test_invalid_measure(weight):
    x = geometry(1, 1)
    x.measure[1] = weight  # Simulate invalid weights after construction.
    with pytest.raises(ValueError, match="weight"):
        IndexMap(x, x, [0, 1]).pushforward_measure()

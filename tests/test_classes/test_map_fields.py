"""Transport in graph coordinates, including directions normal to a section."""

import numpy as np
import pytest

from diffusion_geometry import DiffusionGeometry, IndexMap


def graph(edges, coords, **options):
    return DiffusionGeometry.from_edges(
        np.array(edges).T, immersion_coords=np.array(coords, dtype=float), **options
    )


def segment(**options):
    return graph([(0, 1), (1, 0)], [[0], [1]], **options)


def square(**options):
    forward = [(0, 1), (1, 2), (2, 3), (3, 0)]
    edges = forward + [(j, i) for i, j in forward]
    return graph(edges, [[0, 0], [1, 0], [1, 1], [0, 1]], **options)


def test_inclusion_normal_and_tangent_lengths():
    x, y = segment(), square()
    inclusion = IndexMap(x, y, [0, 1])
    frame = inclusion.along
    target, pulled = frame.frame_ranks()
    np.testing.assert_array_equal(target, [2, 2])
    np.testing.assert_array_equal(pulled, [1, 1])
    normal = np.tile([0., 2.], 2)
    assert normal @ frame.gram @ normal == pytest.approx(1)
    assert normal @ frame.pullback_gram @ normal == pytest.approx(0)
    assert frame.stretch_bound() == pytest.approx(np.sqrt(2))
    assert frame.immersion_bound() == pytest.approx(np.sqrt(2))
    pull = inclusion.pullback_operator(1)
    np.testing.assert_allclose(pull(y.form_space(1).wrap(np.tile([0., 2.], 4))).coeffs, 0)
    v = x.vector_field_space.wrap(np.array([[2., 4.], [6., 8.]]))
    np.testing.assert_allclose(inclusion.differential(v),
                               [[[1, 0], [2, 0]], [[3, 0], [4, 0]]])
    np.testing.assert_allclose(inclusion.pushforward(v).coeffs,
                               [[8, 0, 16, 0, 0, 0, 0, 0],
                                [24, 0, 32, 0, 0, 0, 0, 0]])


def test_projection_retains_distinct_velocities_before_adjoint_transport():
    x, y = square(), segment()
    f = IndexMap(x, y, [0, 1, 1, 0])
    v = x.vector_field_space.wrap(np.arange(1., 9.))
    np.testing.assert_allclose(f.differential(v)[:, 0], [.25, .75, 1.25, 1.75])
    np.testing.assert_allclose(f.pushforward(v).coeffs, [2., 2.])
    assert f.along.immersion_bound() == pytest.approx(0)
    assert f.along.stretch_bound() == pytest.approx(1 / np.sqrt(2))
    pull = f.pullback_operator(1)
    np.testing.assert_allclose(pull.matrix.T @ x.form_space(1).gram,
                               y.form_space(1).gram @ pull.adjoint.matrix)
    with pytest.raises(ValueError, match="source"):
        f.differential(y.vector_field_space.wrap(np.ones(2)))


def test_missing_direction_and_redundant_trials():
    x = segment(function_basis=np.array([[1., 1., 0.], [0., 0., 1.]]))
    identity = IndexMap(x, x, [0, 1])
    assert identity.along.immersion_bound() == pytest.approx(1)
    assert identity.along.stretch_bound() == pytest.approx(1)
    np.testing.assert_allclose(identity.differential(x.vector_field_space.wrap(
        np.array([1., 1., 2.]))), [[1.], [1.]])
    # Centring a deterministic swap kills all target covectors.
    f = IndexMap(x, segment(use_mean_centres=True), [0, 1])
    assert np.isinf(f.along.stretch_bound())
    with pytest.raises(ValueError, match="null"):
        f.differential(x.vector_field_space.wrap(np.ones(3)))
    with pytest.raises(ValueError, match="null"):
        f.pullback_operator(1)

import numpy as np
import plotly.graph_objects as go
import pytest

from diffusion_geometry import DiffusionGeometry
from diffusion_geometry.visualisation import (
    hodge_star_2_form,
    plot_2form_2d,
    plot_2form_3d,
    plot_3form_3d,
    plot_quiver_3d,
    plot_scatter_3d,
)
from figures.paper_plots import linked_html, match_scene_ranges


def test_match_scene_ranges_uses_union_of_data():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(50, 3))
    a = plot_scatter_3d(data)
    b = plot_quiver_3d(data, rng.normal(size=(50, 3)), scale=2.0)
    match_scene_ranges(a, b)
    for axis in "xyz":
        assert a.layout.scene[f"{axis}axis"].range == b.layout.scene[f"{axis}axis"].range
    # The quiver tips reach beyond the points, so the shared range must cover them
    assert a.layout.scene.xaxis.range[1] >= data[:, 0].max()


def test_linked_html_groups_figures_and_loads_plotly_once():
    data = np.random.default_rng(1).normal(size=(20, 3))
    divs = linked_html([plot_scatter_3d(data), plot_scatter_3d(data)], group="g")
    assert len(divs) == 2
    assert all('data-camera-group="g"' in d for d in divs)
    assert "cdn.plot.ly" in divs[0] and "cdn.plot.ly" not in divs[1]
    assert all("plotly_relayouting" in d for d in divs)


def test_match_scene_ranges_includes_surfaces():
    surface = go.Figure(go.Surface(x=[0, 1, 5], y=[0, 2], z=[[0, 1, 2], [3, 4, 9]]))
    points = plot_scatter_3d(np.zeros((1, 3)) - 1)
    surface.update_layout(scene={})
    match_scene_ranges(surface, points)
    scene = points.layout.scene
    assert scene.xaxis.range == (-1, 5)
    assert scene.yaxis.range == (-1, 2)
    assert scene.zaxis.range == (-1, 9)


def _wedge(*axes, d):
    """Ambient matrix of dx_i ∧ dx_j at a single point."""
    i, j = axes
    form = np.zeros((1, d, d))
    form[0, i, j], form[0, j, i] = 1, -1
    return form


def test_hodge_star_follows_the_right_hand_rule():
    assert hodge_star_2_form(_wedge(0, 1, d=2)) == [1]
    for i in range(3):
        # *(dx_j ∧ dx_k) = dx_i for (i, j, k) cyclic
        star = hodge_star_2_form(_wedge((i + 1) % 3, (i + 2) % 3, d=3))
        np.testing.assert_array_equal(star, np.eye(3)[[i]])


@pytest.mark.parametrize("d", [2, 3])
def test_clockwise_vortex_is_negative_in_2d_and_3d(d):
    points = np.random.default_rng(0).uniform(-1, 1, (1000, d))
    dg = DiffusionGeometry.from_point_cloud(points, n_function_basis=30, knn_kernel=32)
    x, y = points[:, 0], points[:, 1]
    vortex = np.stack([y, -x] + [0 * x] * (d - 2), axis=1)
    form = dg.vector_field(vortex).flat().d().to_ambient()
    # d(y dx - x dy) = -2 dx ∧ dy
    interior = (abs(points) < 0.6).all(1)
    assert np.median(form[interior, 0, 1]) < -0.5
    star = hodge_star_2_form(form)
    normal = star if d == 2 else star[:, 2]
    assert np.mean(normal[interior] < 0) > 0.95


def test_dx_dy_has_the_same_colour_in_2d_and_seen_from_above_in_3d():
    red = "rgb(227, 38, 54)"
    disk = plot_2form_2d(np.zeros((1, 2)), _wedge(0, 1, d=2)).data[0]
    assert disk.fillcolor == red
    for sign in (1, -1):
        front, back = plot_2form_3d(np.zeros((1, 3)), sign * _wedge(0, 1, d=3)).data
        # The front disk is red and lies above the plane exactly when the sign is positive
        assert min(front.intensity) > 0.99 and max(back.intensity) < 0.01
        assert np.sign(front.z[0]) == sign and np.sign(back.z[0]) == -sign


def test_positive_volume_form_takes_the_upper_colour():
    volume = np.zeros((2, 3, 3, 3))
    volume[:, 0, 1, 2] = 1, -1
    colours = plot_3form_3d(np.eye(3)[:2], volume).data[0].marker.color
    assert sorted(colours) == [-1, 1]

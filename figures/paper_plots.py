"""Plots used only by the figure notebooks, and HTML pages of 3D plots with linked cameras."""

import inspect
import re

import numpy as np
import plotly.graph_objects as go
from plotly.colors import sample_colorscale

from diffusion_geometry.visualisation import DEFAULT_COLORSCALE, clean_fig


def plot_ellipsoids(
    points,
    tensors,
    scale=1.0,
    n_theta=24,
    n_phi=24,
    magnitude_scaling=True,
    line_color="black",
    line_width=0.0,
):
    """
    Plot symmetric (0,2)-tensors as filled ellipses (2D) or ellipsoids (3D).

    Parameters
    ----------
    points : (n,d)
        Centres of the tensors (2D or 3D).
    tensors : (n,d,d)
        Symmetric matrices representing the (0,2)-tensors in ambient coords.
    scale : float
        Global scaling for all ellipsoids.
    n_theta, n_phi : int
        Sampling resolution for the ellipsoid mesh.
    colorscale : list
        Plotly-style diverging colorscale [[0, color1], [0.5, mid], [1, color2]].
    magnitude_scaling : bool
        Scale axis lengths by the eigenvalue magnitudes.
    line_color : str
        Outline colour for 2D ellipses.
    line_width : float
        Outline width for 2D ellipses.

    Returns
    -------
    fig : go.Figure
        Plotly figure showing the ellipses/ellipsoids.
    """
    points = np.asarray(points, float)
    tensors = np.asarray(tensors, float)
    n, d = tensors.shape[:2]
    if d not in (2, 3):
        raise ValueError("Only 2D or 3D tensors are supported.")

    # --- Eigen-decomposition ---
    eigvals, eigvecs = np.linalg.eigh(tensors)  # (n,d), (n,d,d)
    magnitudes = np.linalg.norm(eigvals, axis=1) ** 0.5
    max_mag = np.max(magnitudes) if np.any(magnitudes) else 1.0
    frac = 0.7 * magnitudes / max_mag

    if d == 2:
        # --- 2D Ellipses ---
        theta = np.linspace(0, 2 * np.pi, n_theta)
        unit_circle = np.stack([np.cos(theta), np.sin(theta)], axis=1)  # (n_theta,2)

        fig = go.Figure()
        for p, V, E, s in zip(points, eigvecs, eigvals, frac):
            radii = scale * np.sqrt(np.abs(E))
            if magnitude_scaling:
                radii *= s
            ellipse = (unit_circle * radii) @ V.T + p
            fig.add_trace(
                go.Scatter(
                    x=ellipse[:, 0],
                    y=ellipse[:, 1],
                    mode="lines",
                    fill="toself",
                    line=dict(color=line_color, width=line_width),
                    fillcolor=line_color,
                    opacity=s,
                    showlegend=False,
                )
            )

        clean_fig(fig)
        return fig

    else:
        # --- 3D Ellipsoids ---
        theta = np.linspace(0, np.pi, n_theta)
        phi = np.linspace(0, 2 * np.pi, n_phi)
        st, ct = np.sin(theta), np.cos(theta)
        sp, cp = np.sin(phi), np.cos(phi)
        Xs = np.outer(st, cp)
        Ys = np.outer(st, sp)
        Zs = np.outer(ct, np.ones_like(phi))

        I, J, K = [], [], []
        for i in range(n_theta - 1):
            for j in range(n_phi - 1):
                base = i * n_phi + j
                I.append(base)
                J.append(base + 1)
                K.append(base + n_phi)
                I.append(base + 1)
                J.append(base + n_phi + 1)
                K.append(base + n_phi)

        fig = go.Figure()
        for p, V, E, s in zip(points, eigvecs, eigvals, frac):
            radii = scale * np.sqrt(np.abs(E))
            if magnitude_scaling:
                radii *= s
            ellipsoid = np.stack([Xs, Ys, Zs], axis=-1) @ np.diag(radii) @ V.T + p
            X, Y, Z = (
                ellipsoid[..., 0].ravel(),
                ellipsoid[..., 1].ravel(),
                ellipsoid[..., 2].ravel(),
            )

            fig.add_trace(
                go.Mesh3d(
                    x=X,
                    y=Y,
                    z=Z,
                    i=I,
                    j=J,
                    k=K,
                    color=line_color,
                    opacity=s,
                    flatshading=True,
                    lighting=dict(diffuse=0.9, specular=0.3),
                    showscale=False,
                )
            )

        clean_fig(fig)
        return fig


def plot_hessian_eig_lines(
    points,
    vecs_ambient,
    vals,
    colorscale=DEFAULT_COLORSCALE,
    scale=1.0,
    line_width=2,
):
    """
    Plot bidirectional lines along Hessian eigenvectors in R^3.

    Parameters
    ----------
    points : (n,3)
        Base coordinates.
    vecs_ambient : (n,3,2)
        Ambient-space eigenvectors at each point (each column one direction).
    vals : (n,2)
        Eigenvalues corresponding to vecs_ambient.
    colorscale : list
        Plotly colorscale for signed eigenvalues.
    scale : float
        Global scaling factor for line length.
    line_width : float
        Width of the lines.
    """
    points = np.asarray(points)
    n = points.shape[0]

    x_all, y_all, z_all, c_all = [], [], [], []

    for i in range(2):  # two eigenvectors per point
        dirs = vecs_ambient[:, :, i]
        mags = np.abs(vals[:, i]) * scale
        colors = vals[:, i]

        for sign in [+1, -1]:
            start = points
            end = points + sign * dirs * mags[:, None]

            # NaN-separated line segments
            x = np.column_stack((start[:, 0], end[:, 0], np.full(n, np.nan))).ravel()
            y = np.column_stack((start[:, 1], end[:, 1], np.full(n, np.nan))).ravel()
            z = np.column_stack((start[:, 2], end[:, 2], np.full(n, np.nan))).ravel()
            c = np.column_stack((colors, colors, np.full(n, np.nan))).ravel()

            x_all.append(x)
            y_all.append(y)
            z_all.append(z)
            c_all.append(c)

    x_all = np.concatenate(x_all)
    y_all = np.concatenate(y_all)
    z_all = np.concatenate(z_all)
    c_all = np.concatenate(c_all)

    # Entries that separate the lines are nan. Any colour will do there.
    position = (c_all - np.nanmin(vals)) / max(np.ptp(vals), 1e-12)
    line_colors = sample_colorscale(colorscale, np.nan_to_num(position))

    fig = go.Figure(
        [
            go.Scatter3d(
                x=x_all,
                y=y_all,
                z=z_all,
                mode="lines",
                line=dict(
                    width=line_width,
                    color=line_colors,
                ),
                hoverinfo="none",
                connectgaps=False,
            ),
        ]
    )

    fig.update_layout(
        scene=dict(aspectmode="data"),
        showlegend=False,
        margin=dict(l=0, r=0, t=0, b=0),
    )
    clean_fig(fig)
    return fig


def plot_heatmap_2d(X, Y, Z, colorscale=None):
    """
    Plot a smooth 2D heatmap for scalar function values on a grid.
    X, Y, Z : 2D arrays (same shape)
    """
    if colorscale is None:
        colorscale = DEFAULT_COLORSCALE

    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=X[0, :],
            y=Y[:, 0],
            z=Z,
            colorscale=colorscale,
            zmin=-np.nanmax(np.abs(Z)),
            zmax=np.nanmax(np.abs(Z)),
            showscale=False,
        )
    )
    fig.update_layout(
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(
            showgrid=False,
            showticklabels=False,
            zeroline=False,
            scaleanchor="x",
            scaleratio=1,
        ),
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=0, r=0, t=0, b=0),
    )
    return fig


def match_scene_ranges(*figs):
    """
    Give every 3D scene in figs the same axis ranges (the union of all their
    data), so panels showing different quantities on one point cloud are framed
    identically and stay aligned when their cameras are linked.
    """
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for fig in figs:
        for t in fig.data:
            if "scene" not in t:  # not a 3D trace
                continue
            # Surfaces may give x and y as grid axes, so treat each axis separately.
            for a, name in enumerate("xyz"):
                if t[name] is None:
                    raise ValueError(f"{t.type} trace needs explicit {name} coordinates")
                values = np.asarray(t[name], float)
                if np.isfinite(values).any():
                    lo[a] = min(lo[a], np.nanmin(values))
                    hi[a] = max(hi[a], np.nanmax(values))
    for fig in figs:
        for k in fig.layout:
            if k.startswith("scene"):
                fig.layout[k].update(
                    xaxis_range=[lo[0], hi[0]],
                    yaxis_range=[lo[1], hi[1]],
                    zaxis_range=[lo[2], hi[2]],
                    aspectmode="data",
                )
    return figs


# Synchronise the cameras of every 3D scene in a figure with those of every other
# figure in the same data-camera-group, continuously while dragging.
_LINK_CAMERAS_JS = """
(function () {
  const gd = document.getElementById('{plot_id}');
  const group = gd.closest('[data-camera-group]');
  if (!group) return;
  const figures = () => [...document.querySelectorAll(
    '[data-camera-group="' + group.dataset.cameraGroup + '"] .js-plotly-plot')];
  const scenesOf = g => Object.keys(g._fullLayout).filter(k => /^scene\\d*$/.test(k));

  function broadcast(ev, fromUser) {
    // Moving this figure from another one also emits plotly_relayout. Passing
    // that echo on would reset the camera of the figure being dragged.
    if (!fromUser && gd._followingCameras) return;
    const key = Object.keys(ev).find(k => /^scene\\d*\\.camera$/.test(k));
    if (!key) return;
    for (const g of figures()) {
      // Never relayout the figure being dragged: that resets its own camera mid-drag.
      if (g === gd) continue;
      const update = {};
      for (const s of scenesOf(g)) update[s + '.camera'] = ev[key];
      g._followingCameras = (g._followingCameras || 0) + 1;
      Plotly.relayout(g, update).finally(() => g._followingCameras--);
    }
  }
  gd.on('plotly_relayouting', ev => broadcast(ev, true));  // emitted only by user drags
  gd.on('plotly_relayout', ev => broadcast(ev, false));    // drag end, scroll zoom, echoes
})();
"""


def linked_html(figs, group="dg", include_plotlyjs="cdn"):
    """
    HTML fragments for figs whose 3D cameras rotate together.

    Each figure becomes its own plot (one scene per figure: Plotly resets the
    camera of a figure being dragged if it is updated mid-drag), wrapped in a
    div filling its container and tagged data-camera-group=group. Every 3D
    scene of every fragment in the same group on a page follows the one being
    dragged. Lay the fragments out with your own HTML/CSS. include_plotlyjs is
    passed to fig.to_html for the first fragment only ("cdn", True, False, or
    a URL/path to plotly.min.js).
    """
    config = {"displayModeBar": False, "responsive": True}
    return [
        f'<div data-camera-group="{group}" style="width:100%;height:100%">'
        + fig.to_html(
            full_html=False,
            include_plotlyjs=include_plotlyjs if i == 0 else False,
            post_script=_LINK_CAMERAS_JS,
            config=config,
            default_width="100%",
            default_height="100%",
        )
        + "</div>"
        for i, fig in enumerate(figs)
    ]


def save_linked_html(
    figs, path, captions=None, cols=None, panel_size=(450, 450), include_plotlyjs="cdn"
):
    """
    Write figs to a standalone HTML page as a grid of panels with linked 3D
    cameras (see linked_html). captions, if given, are HTML strings shown
    under each panel.
    """
    cols = cols or len(figs)
    w, h = panel_size
    cells = ""
    for i, div in enumerate(linked_html(figs, include_plotlyjs=include_plotlyjs)):
        cells += f'<figure style="margin:0"><div style="width:{w}px;height:{h}px">{div}</div>'
        if captions:
            style = "text-align:center;font:italic 20px serif"
            cells += f'<figcaption style="{style}">{captions[i]}</figcaption>'
        cells += "</figure>"
    grid = f"display:grid;grid-template-columns:repeat({cols},{w}px)"
    with open(path, "w", encoding="utf-8") as f:
        f.write(
            '<!DOCTYPE html><html><head><meta charset="utf-8"></head>'
            '<body style="margin:0;background:white">'
            f'<div style="{grid}">{cells}</div></body></html>'
        )


def overpic_labels(
    fig,
    label_function,
    *,
    stretch_x=1.0,
    stretch_y=1.0,
    offset_x=0.0,
    offset_y=0.0,
    tol=1e-6,
    include_2d=True,
    include_3d=True,
    return_strings=False,
):
    """
    Emit Overpic \\put(...) labels centred on each subplot/scene in a Plotly figure.

    Works for 2D (xaxis*/yaxis*) and 3D (scene*) subplots.
    """

    # --- Figure size → Overpic %
    fig_w = fig.layout.width or 1000
    fig_h = fig.layout.height or 800
    if fig_w >= fig_h:
        horiz_span = 100.0
        vert_span = 100.0 * (fig_h / fig_w)
    else:
        vert_span = 100.0
        horiz_span = 100.0 * (fig_w / fig_h)

    panels = []
    layout_dict = fig.layout.to_plotly_json()  # <-- safe dict view

    # --- 2D domains (xaxisN/yaxisN pairs)
    if include_2d:
        x_domains, y_domains = {}, {}
        for k, v in layout_dict.items():
            if not isinstance(v, dict):
                continue
            if k.startswith("xaxis"):
                m = re.match(r"xaxis(\d*)$", k)
                idx = int(m.group(1)) if m and m.group(1) else 1
                dom = v.get("domain")
                if dom:
                    x_domains[idx] = tuple(dom)
            elif k.startswith("yaxis"):
                m = re.match(r"yaxis(\d*)$", k)
                idx = int(m.group(1)) if m and m.group(1) else 1
                dom = v.get("domain")
                if dom:
                    y_domains[idx] = tuple(dom)
        for idx in sorted(set(x_domains) & set(y_domains)):
            x0, x1 = x_domains[idx]
            y0, y1 = y_domains[idx]
            panels.append(
                dict(
                    kind="2d",
                    key=f"xaxis{'' if idx==1 else idx}",
                    cx=0.5 * (x0 + x1),
                    cy=0.5 * (y0 + y1),
                )
            )

    # --- 3D scenes
    if include_3d:
        for k, v in layout_dict.items():
            if not (k.startswith("scene") and isinstance(v, dict)):
                continue
            dom = v.get("domain")
            if dom and "x" in dom and "y" in dom:
                x0, x1 = dom["x"]
                y0, y1 = dom["y"]
                panels.append(
                    dict(kind="3d", key=k, cx=0.5 * (x0 + x1), cy=0.5 * (y0 + y1))
                )

    if not panels:
        raise ValueError("No subplot or scene domains found in figure layout.")

    # --- Group into rows/cols by centre positions
    panels.sort(key=lambda p: (-p["cy"], p["cx"]))
    rows = []
    for p in panels:
        for row in rows:
            if abs(row[0]["cy"] - p["cy"]) < tol:
                row.append(p)
                break
        else:
            rows.append([p])
    for row in rows:
        row.sort(key=lambda p: p["cx"])

    ordered = []
    for r, row in enumerate(rows, start=1):
        for c, p in enumerate(row, start=1):
            p["row"], p["col"] = r, c
            ordered.append(p)

    wants_two_args = len(inspect.signature(label_function).parameters) >= 2
    out = []
    for k, p in enumerate(ordered, start=1):
        xc = 0.5 + (p["cx"] - 0.5) * stretch_x
        yc = 0.5 + (p["cy"] - 0.5) * stretch_y
        x_pct = xc * horiz_span - offset_x
        y_pct = yc * vert_span - offset_y
        label = (
            label_function(p["row"], p["col"]) if wants_two_args else label_function(k)
        )
        out.append(f"\\put({x_pct:.1f},{y_pct:.1f}){{\\makebox(0,0)[c]{{{label}}}}}")

    if return_strings:
        return out
    for s in out:
        print(s)

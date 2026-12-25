from __future__ import annotations
import numpy as np
import plotly
import plotly.graph_objects as go
import plotly.figure_factory as ff
from sklearn.neighbors import NearestNeighbors


DEFAULT_COLORSCALE = ["#166dde", "#d3d3d3", "#e32636"]
CYCLIC_COLORSCALE = ["#166dde", "#d3d3d3", "#e32636", "#166dde"]


def plot_scatter_2d(
    points, color=None, size=6, colorscale=None, cyclic=False, opacity=1.0, amax=None
):
    """
    Simple 2D scatter plot with optional colouring.
    Accepts either:
      - scalar/array colour values (with colorscale)
      - a single string (e.g. 'red', '#ff0000') for uniform colour.
    """
    points = np.asarray(points, float)
    if points.shape[1] != 2:
        raise ValueError("points must be (n,2)")

    if colorscale is None:
        colorscale = CYCLIC_COLORSCALE if cyclic else DEFAULT_COLORSCALE

    fig = go.Figure()
    marker = dict(size=size)

    # Handle opacity (scalar or array)
    if np.isscalar(opacity):
        marker["opacity"] = float(opacity)
    else:
        opacity = np.asarray(opacity, float).reshape(-1)
        if opacity.shape[0] != points.shape[0]:
            raise ValueError("opacity must have length n to match points")
        marker["opacity"] = opacity

    # --- Colour handling ---
    if isinstance(color, str):
        # uniform string colour
        marker["color"] = color
    else:
        if color is None:
            color = np.zeros(points.shape[0])
        color = np.asarray(color, float).reshape(-1)
        if color.shape[0] != points.shape[0]:
            raise ValueError("color must have length n to match points")

        # Normalisation: divergent vs cyclic
        if cyclic:
            cmin, cmax, cmid = 0, 2 * np.pi, np.pi
        else:
            if amax is None:
                amax = (
                    float(np.nanmax(np.abs(color)))
                    if np.any(np.isfinite(color))
                    else 1.0
                )
                if amax == 0:
                    amax = 1.0
            cmin, cmax, cmid = -amax, +amax, 0.0

        marker.update(
            color=color,
            colorscale=colorscale,
            showscale=False,
            cmin=cmin,
            cmax=cmax,
        )
        if cmid is not None:
            marker["cmid"] = cmid

    fig.add_trace(
        go.Scatter(x=points[:, 0], y=points[:, 1], mode="markers", marker=marker)
    )
    clean_fig(fig)
    return fig


def plot_scatter_3d(
    points,
    color=None,
    size=3,
    colorscale=None,
    cyclic=False,
    opacity=1.0,
    amax=None,
    *,
    project_to_2d=False,
    camera=None,
    projection="orthographic",  # "orthographic" or "perspective"
    fov_y_deg=45.0,
    aspect=1.0,
    near=0.1,
    far=100.0,
    ortho_scale=1.0,
    fix_ndc_axes=True,  # keep axes to [-1,1] if projecting
):
    """
    3D scatter with optional projection to 2D.
    If project_to_2d=True, project using camera+projection, then call plot_scatter_2d.
    Colour handling mirrors the 3D path (array or single colour string).
    Points are depth-sorted by distance from camera (furthest first)
    to ensure consistent rendering order.
    """
    points = np.asarray(points, float)
    if points.shape[1] != 3:
        raise ValueError("points must be (n,3)")

    # Validate opacity early so we can reuse for both 3D and projected paths
    if np.isscalar(opacity):
        opacity_scalar = float(opacity)
        opacity_array = None
    else:
        opacity_array = np.asarray(opacity, float).reshape(-1)
        if opacity_array.shape[0] != points.shape[0]:
            raise ValueError("opacity must have length n to match points")
        opacity_scalar = None

    # ---- 3D path ----
    if not project_to_2d:
        # ---------- Depth ordering ----------
        if camera is not None:
            eye = np.array(
                [
                    camera["eye"]["x"],
                    camera["eye"]["y"],
                    camera["eye"]["z"],
                ],
                dtype=float,
            )
            dist = np.linalg.norm(points - eye, axis=1)
            order = np.argsort(dist)[::-1]  # farthest first
            points = points[order]

            if opacity_array is not None:
                opacity_array = opacity_array[order]
            if not isinstance(size, (int, float)):
                size = np.asarray(size)[order]
            if not isinstance(color, str) and color is not None:
                color = np.asarray(color)[order]

        # ---------- Colour + size setup ----------
        if colorscale is None:
            cs = CYCLIC_COLORSCALE if cyclic else DEFAULT_COLORSCALE
        else:
            cs = colorscale

        fig = go.Figure()
        marker = dict(size=size, line=dict(width=0, color="rgba(0,0,0,0)"))

        marker_opacity = opacity_array if opacity_array is not None else opacity_scalar
        marker["opacity"] = marker_opacity

        if isinstance(color, str):
            marker["color"] = color
        else:
            if color is None:
                c = np.zeros(points.shape[0])
            else:
                c = np.asarray(color, float).reshape(-1)
                if c.shape[0] != points.shape[0]:
                    raise ValueError("color must have length n to match points")

            if cyclic:
                cmin, cmax, cmid = 0, 2 * np.pi, None
            else:
                if amax is None:
                    amax = (
                        float(np.nanmax(np.abs(c))) if np.any(np.isfinite(c)) else 1.0
                    )
                    if amax == 0:
                        amax = 1.0
                cmin, cmax, cmid = -amax, +amax, 0.0

            marker.update(color=c, colorscale=cs, showscale=False, cmin=cmin, cmax=cmax)
            if cmid is not None:
                marker["cmid"] = cmid

        fig.add_trace(
            go.Scatter3d(
                x=points[:, 0],
                y=points[:, 1],
                z=points[:, 2],
                mode="markers",
                marker=marker,
            )
        )

        clean_fig(fig)
        if camera is not None:
            fig.update_layout(scene=dict(camera=camera))
        return fig

    # ---- Projected 2D path ----
    if camera is None:
        raise ValueError(
            "camera (eye/center/up) must be provided when project_to_2d=True."
        )

    xy = _project_points(
        points,
        camera,
        mode=projection,
        fov_y_deg=fov_y_deg,
        aspect=aspect,
        near=near,
        far=far,
        ortho_scale=ortho_scale,
    )

    if colorscale is None:
        cs = CYCLIC_COLORSCALE if cyclic else DEFAULT_COLORSCALE
    else:
        cs = colorscale

    fig2d = plot_scatter_2d(
        xy,
        color=(
            color
            if (isinstance(color, str) or color is None)
            else np.asarray(color, float).reshape(-1)
        ),
        size=size,
        colorscale=cs,
        cyclic=cyclic,
        opacity=opacity_array if opacity_array is not None else opacity_scalar,
        amax=amax,
    )

    if fix_ndc_axes:
        fig2d.update_xaxes(range=[-1, 1])
        fig2d.update_yaxes(range=[-1, 1])

    return fig2d


def plot_quiver_2d(
    data,
    quiver,
    scale=1.0,
    arrow_scale=0.4,
    line_width=3,
    color="black",
):
    """
    Simple 2D quiver using Plotly figure_factory.create_quiver.
    The input vectors are pre-scaled by `scale` for predictable behaviour.
    """
    data = np.asarray(data, float)
    quiver = np.asarray(quiver, float)
    if data.shape != quiver.shape or data.shape[1] != 2:
        raise ValueError("data and quiver must be (n,2) arrays.")

    # Pre-scale vectors ourselves so `scale` behaves linearly.
    u = quiver[:, 0] * scale
    v = quiver[:, 1] * scale

    fig = ff.create_quiver(
        data[:, 0],
        data[:, 1],
        u,
        v,
        scale=1.0,  # we've already applied scaling
        arrow_scale=arrow_scale,
        line_width=line_width,
        marker=dict(color=color),
    )
    clean_fig(fig)
    return fig


def plot_quiver_3d(
    data,
    quiver,
    scale=1.0,
    arrow_scale=0.3,
    line_width=5.0,
    shaft_color="black",
    arrow_color="black",
    *,
    project_to_2d=False,
    camera=None,
    projection="orthographic",  # "orthographic" or "perspective"
    fov_y_deg=45.0,
    aspect=1.0,
    near=0.1,
    far=100.0,
    ortho_scale=1.0,  # size of the orthographic window
    quiver2d_color="black",  # forwarded to plot_quiver_2d if projecting
    opacity=None,  # scalar or array-like, per-arrow fade
):
    """
    If project_to_2d is False: render a true 3D quiver (Scatter3d+Mesh3d).
    If True: project (data, data+quiver) to 2D via the given camera & projection,
             then call plot_quiver_2d to get a vector-friendly 2D figure.

    Each arrow runs from data[i] to data[i] + scale * quiver[i]. As in
    plot_quiver_2d, the arrowhead length is arrow_scale times the arrow length,
    so head size is proportional to the pointwise magnitude and does not depend
    on the rest of the data (number of points, spacing, ordering, max norm).

    Parameters
    ----------
    opacity : float or array-like, optional
        Per-arrow fade in [0,1] (scalar or length n). Arrows are blended
        towards white rather than made transparent, which looks the same on a
        white background and needs only one trace for the whole field.
    """
    data = np.asarray(data, float)
    quiver = np.asarray(quiver, float)
    if data.shape != quiver.shape or data.shape[1] != 3:
        raise ValueError("data and quiver must both be (n,3) arrays.")

    if project_to_2d:
        if camera is None:
            raise ValueError(
                "camera (eye/center/up) must be provided when project_to_2d=True."
            )
        xy0 = _project_points(
            data,
            camera,
            mode=projection,
            fov_y_deg=fov_y_deg,
            aspect=aspect,
            near=near,
            far=far,
            ortho_scale=ortho_scale,
        )
        xy1 = _project_points(
            data + quiver,
            camera,
            mode=projection,
            fov_y_deg=fov_y_deg,
            aspect=aspect,
            near=near,
            far=far,
            ortho_scale=ortho_scale,
        )
        q2d = xy1 - xy0
        return plot_quiver_2d(
            xy0,
            q2d,
            scale=scale,
            arrow_scale=arrow_scale,
            line_width=line_width,
            color=quiver2d_color,
        )

    # ---- 3D path ----
    vec = quiver * scale
    lengths = np.linalg.norm(vec, axis=1)
    keep = lengths > 0
    alpha = None
    if opacity is not None:
        alpha = np.clip(np.broadcast_to(np.asarray(opacity, float), len(data)), 0, 1)[keep]
    data, vec, lengths = data[keep], vec[keep], lengths[keep]
    directions = vec / lengths[:, None]
    tips = data + vec
    head_lengths = arrow_scale * lengths
    # Shafts stop at the base of the head so the line never pokes through the apex
    shaft_end = tips - head_lengths[:, None] * directions

    fig = go.Figure()

    # --- Shafts: one Scatter3d, segments separated by NaNs ---
    nan = np.full(len(data), np.nan)
    x, y, z = (np.column_stack((data[:, a], shaft_end[:, a], nan)).ravel() for a in range(3))
    line = dict(color=shaft_color, width=line_width)
    if alpha is not None:
        # Fade towards white via a two-colour scale (one value per segment vertex)
        line.update(color=np.repeat(alpha, 3), colorscale=[[0, "white"], [1, shaft_color]], cmin=0, cmax=1)
    fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines", line=line, showlegend=False))

    # --- Arrowheads: one Mesh3d of cones in data coordinates ---
    verts, i, j, k = _arrowhead_mesh(tips, directions, head_lengths)
    head = dict(color=arrow_color)
    if alpha is not None:
        n_verts = len(verts) // max(len(data), 1)
        head = dict(
            intensity=np.repeat(alpha, n_verts),
            colorscale=[[0, "white"], [1, arrow_color]],
            cmin=0,
            cmax=1,
        )
    fig.add_trace(
        go.Mesh3d(
            x=verts[:, 0],
            y=verts[:, 1],
            z=verts[:, 2],
            i=i,
            j=j,
            k=k,
            flatshading=True,
            lighting=dict(ambient=0.7, diffuse=0.4, specular=0.1),
            hoverinfo="skip",
            showscale=False,
            **head,
        )
    )

    clean_fig(fig)
    return fig


def _arrowhead_mesh(tips, directions, lengths, width=0.35, n_sides=12):
    """
    Triangulated cones for a batch of arrowheads, in data coordinates.

    Cone m has its apex at tips[m], points along directions[m] (unit vectors),
    and has height lengths[m] and base radius width * lengths[m]. Returns the
    vertex array (m*(n_sides+2), 3) and triangle index arrays i, j, k for
    go.Mesh3d.
    """
    m = len(tips)
    # Orthonormal frame (e1, e2) perpendicular to each direction
    helper = np.where(
        np.abs(directions[:, [0]]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]
    )
    e1 = np.cross(directions, helper)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(directions, e1)

    angles = 2 * np.pi * np.arange(n_sides) / n_sides
    base = tips - lengths[:, None] * directions  # (m,3)
    ring = base[:, None, :] + width * lengths[:, None, None] * (
        np.cos(angles)[None, :, None] * e1[:, None, :]
        + np.sin(angles)[None, :, None] * e2[:, None, :]
    )  # (m,n_sides,3)

    # Per cone: [apex, base centre, ring_0, ..., ring_{n_sides-1}]
    verts = np.concatenate([tips[:, None], base[:, None], ring], axis=1)
    verts = verts.reshape(-1, 3).astype(np.float32)  # float32/int32 halve the HTML size

    stride = n_sides + 2
    offset = (stride * np.arange(m))[:, None]
    r0 = offset + 2 + np.arange(n_sides)[None, :]  # (m,n_sides)
    r1 = offset + 2 + (np.arange(n_sides)[None, :] + 1) % n_sides
    apex = np.broadcast_to(offset, r0.shape)
    centre = apex + 1
    # Sides (apex, r0, r1) then base cap (centre, r1, r0)
    i = np.concatenate([apex, centre], axis=1)
    j = np.concatenate([r0, r1], axis=1)
    k = np.concatenate([r1, r0], axis=1)
    return verts, *(a.ravel().astype(np.int32) for a in (i, j, k))


def hodge_star_2_form(omega, orientation: int = +1) -> np.ndarray:
    """
    Compute the Hodge dual of a 2-form represented by ambient skew-symmetric
    matrices ω_ij. Works in 2D or 3D Euclidean ambient coordinates.

    Parameters
    ----------
    omega : ndarray
        Shape (n, d, d), where ω_ij = -ω_ji represents the 2-form at n points.
        The input should already be in Euclidean (ambient) coordinates.
    orientation : {+1, -1}, optional
        Overall orientation sign. +1 corresponds to right-handed coordinates,
        -1 to left-handed (reverses sign of the result).

    Returns
    -------
    star_omega : ndarray
        - For d = 2: shape (n,), scalar field (*ω)
        - For d = 3: shape (n, 3), vector field (*ω)
    """
    if omega.ndim != 3:
        raise ValueError("omega must have shape (n, d, d)")
    d = omega.shape[1]

    if orientation not in (+1, -1):
        raise ValueError("orientation must be +1 or -1")

    # Remove any symmetric part left by rounding.
    omega = orientation * (omega - omega.swapaxes(1, 2)) / 2
    if d == 2:
        # *(dx ∧ dy) = 1
        return omega[:, 0, 1]
    if d == 3:
        # *(dy ∧ dz) = dx, *(dz ∧ dx) = dy, *(dx ∧ dy) = dz
        return np.stack([omega[:, 1, 2], omega[:, 2, 0], omega[:, 0, 1]], axis=1)
    raise ValueError("Only 2D and 3D cases are supported for 2-forms.")


def plot_2form_2d(
    points,
    matrices,
    radius=0.06,
    n_circle=32,
    colorscale=[[0, "#166dde"], [0.5, "#d3d3d3"], [1, "#e32636"]],
    magnitude_scaling=True,
    opacity=1.0,
):
    """
    Visualise 2-forms in 2D as filled circles centered at `points`,
    with no outlines.

    Positive multiples of dx ∧ dy, such as dα for an anticlockwise vortex α,
    take the upper end of the colorscale (red). Negative ones take the lower (blue).
    """
    points = np.asarray(points, float)
    matrices = np.asarray(matrices, float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must be (n,2)")
    if matrices.ndim != 3 or matrices.shape[1:] != (2, 2):
        raise ValueError("matrices must be (n,2,2) skew-symmetric")

    # --- Scalar from 2-form ---
    star = hodge_star_2_form(matrices)
    if np.any(np.isfinite(star)):
        amax = float(np.nanmax(np.abs(star))) or 1.0
    else:
        amax = 1.0

    t = 0.5 + 0.5 * (star / amax)
    r_scale = np.abs(star) / amax if magnitude_scaling else np.ones_like(star)
    radii = radius * r_scale

    # --- Circle geometry ---
    theta = np.linspace(0, 2 * np.pi, int(max(3, n_circle)), endpoint=False)
    unit_circle = np.stack([np.cos(theta), np.sin(theta)], axis=1)

    # Each circle has its own colour, so it needs its own trace.
    circles = points[:, None] + radii[:, None, None] * unit_circle  # (n, n_circle, 2)
    colours = plotly.colors.sample_colorscale(colorscale, list(t))
    fig = go.Figure([
        go.Scatter(
            x=circle[:, 0],
            y=circle[:, 1],
            mode="lines",
            fill="toself",
            line=dict(color="rgba(0,0,0,1)", width=0.0),  # no outline
            fillcolor=colour,
            opacity=float(opacity),
            showlegend=False,
        )
        for circle, colour in zip(circles, colours)
    ])

    clean_fig(fig)
    return fig


def plot_2form_3d(
    points,
    matrices,
    radius=0.1,
    n_circle=12,
    colorscale=[[0, "#166dde"], [0.5, "lightgray"], [1, "#e32636"]],
    magnitude_scaling=True,
    offset=1e-3,
):
    """
    Plot oriented disk pairs orthogonal to 3D axial vectors (2-forms).
    Each vector defines:
        • +offset disk (positive side)
        • -offset disk (negative side)
    The positive side is the one from which the form turns anticlockwise. Seen
    from +z, dx ∧ dy has the same colour as in plot_2form_2d.
    Colour is taken from the colorscale according to |v|/max|v|:
        smallest → middle colour, largest → extreme ends (blue/red).

    Parameters
    ----------
    points : (n,3)
        Disk centres.
    matrices : (n,3,3)
        Axial matrices (normals of disks).
    radius : float
        Base disk radius.
    n_circle : int
        Number of rim vertices per disk (>=3).
    colorscale : list
        Plotly-style diverging colorscale [[0,color1],[0.5,color_mid],[1,color2]].
    magnitude_scaling : bool
        Scale disk radius by |v|.
    offset : float
        Distance separating the ± disks.
    """
    points = np.asarray(points, float)
    matrices = np.asarray(matrices, float)
    vectors = hodge_star_2_form(matrices)  # (n,3)
    n = len(points)

    # === normalise and get magnitudes ===
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1e-12
    n_hat = vectors / norms
    mag = norms[:, 0]
    max_mag = np.max(mag)

    # === build orthonormal bases via numpy kernel ===
    absn = np.abs(n_hat)
    min_axis = np.argmin(absn, axis=1)
    a = np.zeros_like(n_hat)
    a[np.arange(n), min_axis] = 1.0
    e1 = np.cross(a, n_hat)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(n_hat, e1)
    e2 /= np.linalg.norm(e2, axis=1, keepdims=True)

    # === circle coordinates ===
    theta = np.linspace(0, 2 * np.pi, n_circle, endpoint=False)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    r = radius * (mag if magnitude_scaling else np.ones_like(mag))

    rim = points[:, None, :] + r[:, None, None] * (
        cos_t[None, :, None] * e1[:, None, :] + sin_t[None, :, None] * e2[:, None, :]
    )

    offset_vec = offset * n_hat[:, None, :]

    # + and - offset disks
    front = np.concatenate([points[:, None, :] + offset_vec, rim + offset_vec], axis=1)
    back = np.concatenate([points[:, None, :] - offset_vec, rim - offset_vec], axis=1)

    # === triangulation (same for all disks): centre, rim vertex, next rim vertex ===
    n_vert = n_circle + 1
    centres = n_vert * np.arange(n)[:, None]
    ring = 1 + np.arange(n_circle)
    I = np.repeat(centres, n_circle)
    J = (centres + ring).ravel()
    K = (centres + np.roll(ring, -1)).ravel()

    # === colour intensity along colourscale ===
    # map |v|/max|v| -> [0.5,1] for front, [0,0.5] for back
    norm_frac = mag / (max_mag + 1e-12)
    C_front = 0.5 + 0.5 * norm_frac  # mid→red
    C_back = 0.5 - 0.5 * norm_frac  # mid→blue

    def mesh_from_disks(verts, C):
        X, Y, Z = verts.reshape(-1, 3).T
        C_rep = np.repeat(C, n_vert)
        return go.Mesh3d(
            x=X,
            y=Y,
            z=Z,
            i=I,
            j=J,
            k=K,
            intensity=C_rep,
            colorscale=colorscale,
            cmin=0,
            cmax=1,
            # flatshading=True,
            # lighting=dict(diffuse=0.9, specular=0.2),
            showscale=False,
        )

    fig = go.Figure()
    fig.add_trace(mesh_from_disks(front, C_front))
    fig.add_trace(mesh_from_disks(back, C_back))

    clean_fig(fig)
    return fig


def plot_3form_3d(
    points,
    tensors,
    base_size=0.0,
    size_scale=30.0,
    colorscale=[[0, "#166dde"], [0.5, "#d3d3d3"], [1, "#e32636"]],
    magnitude_scaling=True,
    opacity=1.0,
    camera=None,
):
    """
    Visualise 3-forms in 3D as variable-size/colour markers using plot_scatter_3d.
    Positive multiples of dx ∧ dy ∧ dz take the upper end of the colorscale (red).
    Points are ordered by distance from the camera (furthest first) to ensure
    correct rendering order.
    """
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (n,3)")

    tensors = np.asarray(tensors, float)
    if tensors.ndim != 4 or tensors.shape[1:] != (3, 3, 3):
        raise ValueError("tensors must have shape (n,3,3,3)")

    # Extract scalar component ω_{012}
    values = tensors[:, 0, 1, 2]
    colour = values

    # Determine sizes
    if magnitude_scaling:
        abs_vals = np.abs(values)
        vmax = np.nanmax(abs_vals) if np.any(np.isfinite(abs_vals)) else 1.0
        norm = abs_vals / vmax if vmax != 0 else abs_vals
        sizes = base_size + size_scale * norm
    else:
        sizes = np.full(values.shape, base_size)

    # ---------- Order points by distance from camera ----------
    if camera is not None:
        # Extract camera eye position
        eye = np.array(
            [
                camera["eye"]["x"],
                camera["eye"]["y"],
                camera["eye"]["z"],
            ],
            dtype=float,
        )

        # Compute distances and sort by descending (furthest first)
        dist = np.linalg.norm(points - eye, axis=1)
        order = np.argsort(dist)[::-1]

        points = points[order]
        colour = colour[order]
        sizes = sizes[order]

    # ---------- Plot ----------
    fig = plot_scatter_3d(
        points,
        color=colour,
        size=sizes,
        colorscale=colorscale,
        cyclic=False,
        camera=camera,  # propagate camera if supported
    )

    # Apply marker opacity and remove white outline
    for trace in fig.data:
        trace.marker.opacity = opacity
        trace.marker.line = dict(width=0, color="rgba(0,0,0,0)")

    # ---------- Set camera ----------
    if camera is not None:
        fig.update_layout(scene=dict(camera=camera))

    return fig


def clean_fig(fig):
    """
    Completely clean 2D and 3D Plotly figures:
      • Removes all colorbars (both trace-level and global coloraxes)
      • Hides axes, ticks, gridlines, labels, and backgrounds
      • Enforces equal aspect ratios for 2D plots
      • Works with multi-subplot figures containing 3D scenes
    """
    # --- Remove colorbars from traces ---
    for trace in fig.data:
        if hasattr(trace, "showscale"):
            trace.showscale = False
        if hasattr(trace, "colorbar"):
            trace.colorbar = None
        # Some 3D traces may carry shared coloraxis references
        if hasattr(trace, "coloraxis"):
            trace.coloraxis = None

    # --- Basic layout cleanup ---
    fig.update_layout(
        showlegend=False,
        coloraxis_showscale=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
        title="",
        margin=dict(l=0, r=0, t=0, b=0),
    )

    # --- Handle all 2D subplots ---
    x_axes = [k for k in fig.layout if k.startswith("xaxis")]
    y_axes = [k for k in fig.layout if k.startswith("yaxis")]

    for k in x_axes + y_axes:
        fig.layout[k].update(
            showgrid=False,
            showticklabels=False,
            showline=False,
            zeroline=False,
            title="",
        )

    # --- Disable automatic margins ---
    for axis in fig.layout:
        if axis.startswith("xaxis") or axis.startswith("yaxis"):
            fig.layout[axis].automargin = False

    # # --- Enforce 1:1 aspect ratio for each 2D subplot ---
    for i, xk in enumerate(x_axes, start=1):
        suffix = "" if i == 1 else str(i)
        if f"yaxis{suffix}" in fig.layout:
            fig.layout[f"yaxis{suffix}"].update(scaleanchor=f"x{suffix}", scaleratio=1)

    # --- Handle all 3D scenes (scene, scene2, ...) ---
    for k in fig.layout:
        if k.startswith("scene"):
            fig.layout[k].update(
                xaxis=dict(
                    visible=False,
                    showbackground=False,
                    showgrid=False,
                    zeroline=False,
                    showticklabels=False,
                    title="",
                ),
                yaxis=dict(
                    visible=False,
                    showbackground=False,
                    showgrid=False,
                    zeroline=False,
                    showticklabels=False,
                    title="",
                ),
                zaxis=dict(
                    visible=False,
                    showbackground=False,
                    showgrid=False,
                    zeroline=False,
                    showticklabels=False,
                    title="",
                ),
                aspectmode="data",
            )

    return fig


# ---------- Camera + projection helpers ----------


def _normalize(v, eps=1e-12):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def _build_view(camera):
    # camera = {"eye":{x,y,z}, "center":{x,y,z}, "up":{x,y,z}}
    E = np.array([camera["eye"][k] for k in ("x", "y", "z")], dtype=float)
    C = np.array([camera["center"][k] for k in ("x", "y", "z")], dtype=float)
    U = np.array([camera["up"][k] for k in ("x", "y", "z")], dtype=float)

    f = _normalize(C - E)  # forward
    r = _normalize(np.cross(f, U))  # right
    u = np.cross(r, f)  # true up

    R = np.stack([r, u, -f], axis=0)  # rows: r, u, -f
    t = -R @ E

    V = np.eye(4)
    V[:3, :3] = R
    V[:3, 3] = t
    return V


def _perspective_matrix(fov_y_deg=45.0, aspect=1.0, near=0.1, far=100.0):
    f = 1.0 / np.tan(0.5 * np.deg2rad(fov_y_deg))
    P = np.zeros((4, 4))
    P[0, 0] = f / aspect
    P[1, 1] = f
    P[2, 2] = (far + near) / (near - far)
    P[2, 3] = (2 * far * near) / (near - far)
    P[3, 2] = -1.0
    return P


def _ortho_matrix(l, r, b, t, n=0.1, f=100.0):
    P = np.eye(4)
    P[0, 0] = 2.0 / (r - l)
    P[1, 1] = 2.0 / (t - b)
    P[2, 2] = -2.0 / (f - n)
    P[0, 3] = -(r + l) / (r - l)
    P[1, 3] = -(t + b) / (t - b)
    P[2, 3] = -(f + n) / (f - n)
    return P


def _project_points(
    points3d,
    camera,
    mode="orthographic",
    fov_y_deg=45.0,
    aspect=1.0,
    near=0.1,
    far=100.0,
    ortho_scale=1.0,
):
    """
    Returns Nx2 projected coordinates in NDC ([-1,1]x[-1,1]).
    """
    V = _build_view(camera)
    if mode == "perspective":
        P = _perspective_matrix(fov_y_deg=fov_y_deg, aspect=aspect, near=near, far=far)
    else:
        # symmetric ortho window around the target
        l = -ortho_scale
        r = ortho_scale
        b = -ortho_scale
        t = ortho_scale
        P = _ortho_matrix(l, r, b, t, n=near, f=far)

    X = np.c_[np.asarray(points3d, float), np.ones(len(points3d))]
    clip = (P @ (V @ X.T)).T
    if mode == "perspective":
        w = np.maximum(np.abs(clip[:, 3]), 1e-12)
        ndc = clip[:, :3] / w[:, None]
    else:
        ndc = clip[:, :3]
    return ndc[:, :2]


def plot_tangent_planes_3d(tangent_bundle, data_input, angle=(3, 3, 4), zoom=None):
    data = data_input[:, :3]
    nbrs = NearestNeighbors(n_neighbors=4, algorithm='auto').fit(data)
    distances, _ = nbrs.kneighbors(data)
    rho = distances[:, 1:].mean(axis=1)
    tangent_bundle_rescaled = 0.4 * np.median(rho) * tangent_bundle[:, :3]

    n = data.shape[0]

    p1 = data + tangent_bundle_rescaled[:, :, 0] + tangent_bundle_rescaled[:, :, 1]
    p2 = data + tangent_bundle_rescaled[:, :, 1] - tangent_bundle_rescaled[:, :, 0]
    p3 = data - tangent_bundle_rescaled[:, :, 0] - tangent_bundle_rescaled[:, :, 1]
    p4 = data - tangent_bundle_rescaled[:, :, 1] + tangent_bundle_rescaled[:, :, 0]
    all_p = np.concatenate((p1, p2, p3, p4), axis=0)

    indices = np.arange(n)
    simplices_1 = np.stack((indices, indices + n, indices + 2 * n)).T
    simplices_2 = np.stack((indices, indices + 2 * n, indices + 3 * n)).T
    simplices = np.concatenate((simplices_1, simplices_2), axis=0)
    simplices = simplices.reshape(2 * n, 3)

    fig = ff.create_trisurf(x=all_p[:, 0],
                            y=all_p[:, 1],
                            z=all_p[:, 2],
                            colormap=["#8ab6ee", "#e53b4a"],
                            simplices=simplices,
                            show_colorbar=False,
                            plot_edges=False,
                            title=None)

    angle_a = np.array(angle, dtype=float)
    angle_a /= np.linalg.norm(angle_a)

    scale = np.linalg.norm(data, axis=1).max()
    if zoom is None:
        zoom = 1 / scale
    scale *= zoom
    camera = dict(
        eye=dict(x=6 * angle_a[0] / scale,
                 y=6 * angle_a[1] / scale,
                 z=8 * angle_a[2] / scale),
        center=dict(x=0, y=0, z=0),
        up=dict(x=0, y=0, z=1)
    )

    fig.update_layout(width=1000, height=700, margin=dict(l=0, r=0, t=0, b=0))

    fig.update_layout(scene_camera=camera,
                      scene=dict(aspectmode='data',
                                 xaxis=dict(visible=False),
                                 yaxis=dict(visible=False),
                                 zaxis=dict(visible=False)))

    return fig

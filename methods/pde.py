import numpy as np
import plotly.express as px

from diffusion_geometry.operators import LinearOperator
from diffusion_geometry.tensors import Function


def solve_differential_operator(
    operator: LinearOperator, initial_condition: Function, t_values
):
    """Solve df/dt = Af from an initial condition. Returns a batch with f(t) for each t."""
    # f(t) = ∑ c_i exp(λ_i t) v_i, where the eigenfunctions v_i are the rows of vecs.
    vals, vecs = operator.spectrum()
    coeffs = np.linalg.lstsq(vecs.coeffs.T, initial_condition.coeffs, rcond=None)[0]
    ft = (np.exp(np.multiply.outer(t_values, vals)) * coeffs) @ vecs.coeffs
    return initial_condition.space.wrap(ft)


def gif_from_functions(
    ft,
    data,
    fps=30,
    range_color=None,
    color_continuous_scale="Viridis",
    filename="evolution",
):
    import imageio.v2 as imageio

    ft_pointwise = ft.to_pointwise_basis().real

    if range_color is None:
        range_color = [np.min(ft_pointwise.T), np.max(ft_pointwise.T)]

    frames = []

    print(f"Creating GIF with {ft.shape[0]} frames")
    for f in ft_pointwise:
        fig = px.scatter(
            x=data[:, 0],
            y=data[:, 1],
            color=f,
            color_continuous_scale=color_continuous_scale,
            range_color=range_color,
        )
        fig.update_layout(
            coloraxis_showscale=False,
            plot_bgcolor="white",
            paper_bgcolor="white",
            xaxis=dict(
                showgrid=False,
                showticklabels=False,
                showline=False,
                zeroline=False,
                title="",
            ),
            yaxis=dict(
                showgrid=False,
                showticklabels=False,
                showline=False,
                zeroline=False,
                title="",
            ),
            title="",
            margin=dict(l=0, r=0, t=0, b=0),
        )

        frames.append(imageio.imread(fig.to_image("png")))

    imageio.mimsave(filename + ".gif", frames, fps=fps, loop=0)

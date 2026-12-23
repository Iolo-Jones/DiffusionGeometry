import numpy as np

from diffusion_geometry._array import asarray, is_complex, is_torch, namespace, ones


def integration_weights(measure, n: int, like, degrees) -> np.ndarray:
    """
    Return the n masses μᵢ used in ∫ f dμ = ∑ᵢ μᵢ fᵢ.

    Changing these leaves the walk P unchanged.

    Parameters
    ----------
    measure : {"uniform", "kernel"} or array
        Uniform mass 1/n gives every observation equal weight. Kernel mass is
        the degree of each point divided by their sum. An array gives the
        masses directly, and we keep its scale and zero entries.
    n : int
        Number of points.
    like : array
        Array whose dtype and device a torch measure follows.
    degrees : callable
        Computes the degrees in the kernel if they are needed.
    """
    if n == 0:
        raise ValueError("A measure needs at least one point.")
    if isinstance(measure, str) and measure == "uniform":
        weights = ones(n, like) / n if is_torch(like) else np.full(n, 1 / n)
    elif isinstance(measure, str) and measure == "kernel":
        weights = degrees()
        weights = weights / weights.sum()
    elif isinstance(measure, str):
        raise ValueError(f"Unknown measure: {measure}")
    else:
        weights = asarray(measure, like)
    if (
        weights.shape != (n,)
        or is_complex(weights)
        or not (namespace(weights).isfinite(weights) & (weights >= 0)).all()
    ):
        raise ValueError("Expected a measure with one finite nonnegative mass per point.")
    return weights if is_torch(weights) else weights.astype(float)

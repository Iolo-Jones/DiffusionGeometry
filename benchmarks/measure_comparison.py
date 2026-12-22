"""What population does a constant fit describe? Run python -m benchmarks.measure_comparison."""
import numpy as np

from diffusion_geometry import DiffusionGeometry


def compare(seed):
    # X = U² for uniform U on [0,1]. The population mean of X² is 1/5.
    x = np.random.default_rng(seed).uniform(size=128)**2
    distances = np.abs(x[:, None] - x)
    neighbours = distances.argsort(axis=1)[:, :16]
    local = np.take_along_axis(distances, neighbours, axis=1)
    kernel = np.exp(-0.5 * (local / .1)**2)
    kernel /= kernel.sum(axis=1, keepdims=True)

    def constant_fit(measure):
        geometry = DiffusionGeometry.from_knn_kernel(
            neighbours, kernel, x[:, None], measure=measure,
            function_basis=np.ones((len(x), 1)), regularisation_method="none"
        )
        return geometry.function(x**2).coeffs.item()

    uniform = constant_fit("uniform")
    np.testing.assert_allclose(uniform, np.mean(x**2))
    return uniform, constant_fit("kernel")


if __name__ == "__main__":
    uniform, kernel = np.array([compare(seed) for seed in range(100)]).T
    for name, estimates in [("uniform", uniform), ("kernel", kernel)]:
        error = estimates - .2
        print(f"{name}: bias {error.mean():.6f}, RMSE {np.sqrt(np.mean(error**2)):.6f}")
    print("Mean absolute change in fit:", np.mean(np.abs(uniform - kernel)))

"""Does a small Gram eigenvalue signal noise or a useful direction?

Run python -m benchmarks.fit_sensitivity. Every solver sees identical noisy
training values and the same clean test points within a replicate.
"""
import numpy as np

from diffusion_geometry.utils.gram import solve_gram


def trials(x, scale):
    # Scaling a column changes its Gram eigenvalue but preserves the span.
    return np.column_stack((np.ones_like(x), x, scale * np.cos(np.pi * x)))


def errors(seed, scale, amplitude):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, 128)
    test = rng.uniform(-1, 1, 512)
    observed = x + amplitude * np.cos(np.pi * x) + rng.normal(0, 0.2, x.size)
    truth = test + amplitude * np.cos(np.pi * test)
    basis = trials(x, scale)
    gram = basis.T @ basis / x.size
    load = basis.T @ observed / x.size
    fits = {
        "direct": solve_gram(gram, load, method="direct"),
        "cutoff 1e-5": solve_gram(gram, load),
        "cutoff 1e-8": solve_gram(gram, load, cutoff=1e-8),
        "ridge 1e-5": solve_gram(gram, load, method="tikhonov", alpha=1e-5),
        "ridge 1e-8": solve_gram(gram, load, method="tikhonov", alpha=1e-8),
    }
    prediction = trials(test, scale)
    return {name: np.sqrt(np.mean((prediction @ fit - truth)**2))
            for name, fit in fits.items()}


if __name__ == "__main__":
    for amplitude, scale in [(0, .001), (.5, .001), (.5, 1)]:
        print(f"amplitude={amplitude}, scale={scale}")
        runs = [errors(seed, scale, amplitude) for seed in range(40)]
        for name in runs[0]:
            rmse = np.array([run[name] for run in runs])
            print(f"{name:14s} mean RMSE {rmse.mean():.5f}, SD {rmse.std(ddof=1):.5f}")

"""Run python -m benchmarks.gram_ablation [--save inputs.npz] from the repo root.

One noisy training cloud and clean validation set for every fit. Times and
tracemalloc peaks describe one solve including diagnostics, not process RSS.
"""

import argparse
from time import perf_counter
import tracemalloc

import numpy as np

from diffusion_geometry.utils.gram import solve_gram


def main(save=None):
    rng = np.random.default_rng(42)
    x = rng.uniform(-1, 1, 512)
    train = slice(0, 256)
    test = slice(256, None)
    clean = np.sin(2 * x)
    noise = rng.normal(0, 0.1, x.size)
    weights = np.full(256, 1 / 256)
    design = np.vander(x, 6)
    _, r = np.linalg.qr(np.sqrt(weights[:, None]) * design[train])
    basis = np.linalg.solve(r.T, design.T).T
    trials = {
        "orthogonal": basis,
        "duplicate": np.column_stack((basis, basis[:, 0])),
        "near": np.column_stack((basis, basis[:, 0] + 1e-4 * x**6)),
        "rescaled": basis * [1e-3, 1, 1, 1, 1, 1],
    }
    inputs = dict(x=x, clean=clean, noise=noise, weights=weights)
    print("basis method parameter dimension coeff_norm validation_rmse residual ms peak_bytes")
    for name, trial in trials.items():
        training_basis = trial[train]
        gram = training_basis.T @ (weights[:, None] * training_basis)
        rhs = training_basis.T @ (weights * (clean + noise)[train])
        inputs[name] = trial
        inputs[name + "_rhs"] = rhs
        scale = np.linalg.eigvalsh(gram)[-1]
        cases = []
        if np.linalg.matrix_rank(gram) == gram.shape[0]:
            cases.append(("direct", {}))
        for value in scale * np.array([1e-14, 1e-8, 1e-4, 1e-2]):
            cases.extend([("cutoff", dict(cutoff=value)), ("tikhonov", dict(alpha=value))])
        for method, params in cases:
            tracemalloc.start()
            start = perf_counter()
            c, info = solve_gram(gram, rhs, method=method, return_info=True, **params)
            elapsed = perf_counter() - start
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            error = np.sqrt(np.mean((trial[test] @ c - clean[test]) ** 2))
            parameter = next(iter(params.values()), 0)
            print(name, method, parameter, info["effective_dimension"],
                  np.linalg.norm(c), error, info["residual"], elapsed * 1000, peak)
    if save:
        np.savez(save, **inputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save")
    main(parser.parse_args().save)

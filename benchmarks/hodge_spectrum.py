"""
Time the spectrum of the Hodge Laplacian on k-forms, from points on a torus in R³.

Run `python -m benchmarks.hodge_spectrum numpy` (or cpu, cuda) from the repository
root. Set OMP_NUM_THREADS to choose the number of CPU threads.
"""

import argparse
from itertools import combinations_with_replacement
from statistics import median
from time import perf_counter

import numpy as np

from diffusion_geometry import DiffusionGeometry
from diffusion_geometry._array import namespace


def torus(n, seed=0):
    """Uniform sample of the torus with radii 2 and 1, by rejection."""
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, 2 * np.pi, (4 * n + 100, 2))
    keep = rng.uniform(0, 3, len(angles)) < 2 + np.cos(angles[:, 1])
    a, b = angles[keep][:n].T
    radius = 2 + np.cos(b)
    return np.stack((radius * np.cos(a), radius * np.sin(a), np.sin(b)), axis=1)


def polynomials(x):
    """
    50 orthonormal polynomials in the coordinates, of degree at most 5.

    The torus solves a quartic equation, which expresses z⁴ in the other
    monomials. We leave out its multiples to keep the basis independent.
    """
    exponents = [
        c
        for k in range(6)
        for c in combinations_with_replacement(range(x.shape[1]), k)
        if c.count(2) < 4
    ][:50]
    xp = namespace(x)
    monomials = [x[:, list(c)].prod(1) if c else xp.ones_like(x[:, 0]) for c in exponents]
    return xp.linalg.qr(xp.stack(monomials, 1))[0] * len(x) ** 0.5


def spectrum(x, k, basis):
    """All eigenvalues and eigenforms of the Laplacian on k-forms."""
    functions = polynomials(x) if basis == "polynomials" else None
    dg = DiffusionGeometry.from_point_cloud(
        x,
        knn_kernel=32,
        fixed_bandwidth=0.5,
        function_basis=functions,
        n_function_basis=50,
        n_coefficients=50,
    )
    values, forms = dg.laplacian(k).spectrum()
    float(values[0])  # wait for the GPU
    return values, forms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["numpy", "cpu", "cuda"])
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    print("basis,k,n,seconds")
    for n in args.sizes:
        x = torus(n)
        if args.backend != "numpy":
            import torch

            x = torch.as_tensor(x, device=args.backend).float()
        for basis in ("eigenfunctions", "polynomials"):
            for k in range(3):
                times = []
                for _ in range(args.repeats + 1):
                    start = perf_counter()
                    spectrum(x, k, basis)
                    times.append(perf_counter() - start)
                # The first run includes start-up costs
                print(f"{basis},{k},{n},{median(times[1:]):.4f}", flush=True)


if __name__ == "__main__":
    main()

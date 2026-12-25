"""
Time homology up to degree 2 for points on a torus, against persistent homology.

Run from the repository root, with ripser and gudhi installed. Choose the cores with taskset
and give torch one thread for each. Include both hardware threads of every core, as
torch can stall when its threads fill all the CPUs it may use. On a machine where CPUs
i and i + 192 share a core, this uses eight cores:

    export OMP_NUM_THREADS=8
    taskset -c 0-7,192-199 python -m benchmarks.homology_scaling torch >> times.csv
    taskset -c 0-7,192-199 python -m benchmarks.homology_scaling alpha >> times.csv

With "cuda" the workers are all the visible GPUs, and otherwise they are cores. Torch uses
the eigenfunctions of the kernel as its basis, or polynomials with `--polynomials`.
"""

import argparse
import gc
import os
from time import perf_counter

import numpy as np

from benchmarks.hodge_spectrum import polynomials, torus

SIZES = [m * 10**k for k in range(2, 7) for m in (2, 5, 10)]
DEVICES = {"torch": "cpu", "cuda": "cuda"}


def points(n, dimension):
    """A torus in R³, with noise of standard deviation 0.1 in every further dimension."""
    noise = np.random.default_rng(1).normal(0, 0.1, (n, dimension - 3))
    return np.hstack((torus(n), noise))


def torch_times(x, device="cpu", polynomial=False):
    """
    Seconds from the points to all eigenforms in degrees up to 0, 1 and 2.
    On "cuda" these use every visible GPU.
    """
    import torch

    from benchmarks.multi_gpu import MultiGPU
    from diffusion_geometry import DiffusionGeometry

    several = device == "cuda" and torch.cuda.device_count() > 1
    geometry = MultiGPU if several else DiffusionGeometry
    x = torch.as_tensor(x, device=device).float()
    start, times = perf_counter(), []
    basis = polynomials(x) if polynomial else None
    dg = geometry.from_point_cloud(x, knn_kernel=32, function_basis=basis)
    for k in range(3):
        dg.laplacian(k).spectrum()  # ends on the CPU, so the GPU has finished
        times.append((k, perf_counter() - start))
    return times


def ripser_times(x, degree):
    """Seconds from the points to the persistence diagrams in degrees up to `degree`."""
    from ripser import ripser

    start = perf_counter()
    ripser(x, maxdim=degree)
    return [(degree, perf_counter() - start)]


def alpha_times(x):
    """
    Seconds from the points to the persistence diagrams of their alpha complex.
    GUDHI finds all three degrees at once, so there is one time for all.
    """
    from gudhi import AlphaComplex

    start = perf_counter()
    complex = AlphaComplex(x).create_simplex_tree()
    complex.prune_above_dimension(3)  # larger simplices only affect higher degrees
    complex.compute_persistence(homology_coeff_field=2)
    return [(2, perf_counter() - start)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("method", choices=["torch", "cuda", "ripser", "alpha"])
    parser.add_argument("--degree", type=int, default=1, help="highest degree, for ripser")
    parser.add_argument("--dimension", type=int, default=3, help="of the space around the torus")
    parser.add_argument("--polynomials", action="store_true", help="as the basis, for torch")
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    args = parser.parse_args()
    method, workers = args.method, os.environ["OMP_NUM_THREADS"]
    if method == "cuda":
        import torch

        # For example "A10", from "NVIDIA A10".
        method, workers = torch.cuda.get_device_name().split()[1], torch.cuda.device_count()

    if args.polynomials:
        method += " polynomials"

    def run(n):
        gc.collect()  # a geometry refers to itself, so the last one is still in memory
        x = points(n, args.dimension)
        if args.method == "ripser":
            return ripser_times(x, args.degree)
        if args.method == "alpha":
            return alpha_times(x)
        return torch_times(x, DEVICES[args.method], args.polynomials)

    run(200)  # the first run includes start-up costs
    for n in args.sizes:
        for degree, seconds in run(n):
            print(f"{method},{workers},{args.dimension},{degree},{n},{seconds:.5f}", flush=True)


if __name__ == "__main__":
    main()

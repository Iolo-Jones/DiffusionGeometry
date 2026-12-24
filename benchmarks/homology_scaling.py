"""
Time homology up to degree 2 for points on a torus, against persistent homology.

Run from the repository root, with ripser and gudhi installed. Choose the cores with taskset
and give torch one thread for each. Include both hardware threads of every core, as
torch can stall when its threads fill all the CPUs it may use. On a machine where CPUs
i and i + 192 share a core, this uses eight cores:

    export OMP_NUM_THREADS=8
    taskset -c 0-7,192-199 python -m benchmarks.homology_scaling torch >> times.csv
    taskset -c 0-7,192-199 python -m benchmarks.homology_scaling alpha >> times.csv
"""

import argparse
import os
from time import perf_counter

import numpy as np

from benchmarks.hodge_spectrum import torus

SIZES = [200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]


def points(n, dimension):
    """A torus in R³, with noise of standard deviation 0.1 in every further dimension."""
    noise = np.random.default_rng(1).normal(0, 0.1, (n, dimension - 3))
    return np.hstack((torus(n), noise))


def torch_times(x):
    """Seconds from the points to all eigenforms in degrees up to 0, 1 and 2."""
    import torch

    from diffusion_geometry import DiffusionGeometry

    x = torch.as_tensor(x).float()
    start, times = perf_counter(), []
    dg = DiffusionGeometry.from_point_cloud(x, knn_kernel=32)
    for k in range(3):
        dg.laplacian(k).spectrum()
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
    AlphaComplex(x).create_simplex_tree().compute_persistence(homology_coeff_field=2)
    return [(2, perf_counter() - start)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("method", choices=["torch", "ripser", "alpha"])
    parser.add_argument("--degree", type=int, default=1, help="highest degree, for ripser")
    parser.add_argument("--dimension", type=int, default=3, help="of the space around the torus")
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    args = parser.parse_args()
    cores = os.environ["OMP_NUM_THREADS"]

    def run(n):
        x = points(n, args.dimension)
        if args.method == "ripser":
            return ripser_times(x, args.degree)
        return {"torch": torch_times, "alpha": alpha_times}[args.method](x)

    run(200)  # the first run includes start-up costs
    for n in args.sizes:
        for degree, seconds in run(n):
            print(f"{args.method},{cores},{args.dimension},{degree},{n},{seconds:.5f}", flush=True)


if __name__ == "__main__":
    main()

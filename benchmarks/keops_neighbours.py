"""
Compare the native GPU search with KeOps, to choose between them in knn_graph.

Run `python -m benchmarks.keops_neighbours` on a CUDA machine. The first call in
each dimension compiles a formula, which KeOps then keeps on disk.
"""

from time import perf_counter

import torch

from diffusion_geometry.core.diffusion.neighbours import _gpu_search, _keops_search


def seconds(search, x):
    torch.cuda.synchronize()
    start = perf_counter()
    search(x, 32)
    torch.cuda.synchronize()
    return perf_counter() - start


def main():
    print(torch.__version__, torch.cuda.get_device_name())
    torch.manual_seed(42)
    print("dimension  points  native (ms)  KeOps (ms)")
    for d in (5, 10, 20, 50, 200):
        points = torch.randn(100_000, d, device="cuda")
        first = seconds(_keops_search, points[:1000])
        for n in (10_000, 20_000, 50_000, 100_000):
            native, keops = (
                1000 * min(seconds(search, points[:n]) for _ in range(3))
                for search in (_gpu_search, _keops_search)
            )
            print(f"{d:9d} {n:7d} {native:12.0f} {keops:11.0f}")
        print(f"The first KeOps call took {first:.1f} s.")


if __name__ == "__main__":
    main()

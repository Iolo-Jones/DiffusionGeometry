"""Run python -m benchmarks.torch_geometry on a CPU or CUDA machine."""

from statistics import median
from time import perf_counter

import torch

from diffusion_geometry import DiffusionGeometry
from diffusion_geometry.core.diffusion.torch_ops import edge_pairing, neighbours


def measure(label, function):
    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    times = []
    peak = ""
    for _ in range(8):
        sync()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            initial = torch.cuda.memory_allocated()
        start = perf_counter()
        result = function()
        sync()
        times.append(perf_counter() - start)
    if torch.cuda.is_available():
        extra = torch.cuda.max_memory_allocated() - initial
        peak = f"  {extra / 2**20:.1f} MiB peak extra"
    print(f"{label:26} {median(times[1:]) * 1000:8.2f} ms{peak}")
    return result


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(torch.__version__, device, torch.get_num_threads(), "CPU threads")
    torch.manual_seed(42)
    n, k, m = 4096, 16, 32
    x = torch.randn(n, 3, device=device)
    for block in (256, 1024, n):
        _, j = measure(f"kNN block {block}", lambda: neighbours(x, k, block))
    p = torch.full((n, k), 1 / k, device=device)
    u = torch.randn(n, m, device=device, requires_grad=True)

    def loss(fused):
        dg = DiffusionGeometry.from_knn_kernel(j, p, x, function_basis=u)
        if fused:
            matrix = dg.laplacian(0).weak
        else:
            matrix = torch.einsum("i,ijk->jk", dg.measure, dg.cache.gamma_functions)
        (gradient,) = torch.autograd.grad(matrix.trace(), u)
        return matrix.detach(), gradient

    local = measure("pointwise then integrate", lambda: loss(False))
    fused = measure("integrate steps directly", lambda: loss(True))
    torch.testing.assert_close(local, fused, atol=1e-5, rtol=1e-4)

    rows = torch.arange(n, device=device)
    i = torch.randint(n, (n * k,), device=device)
    weights = torch.bincount(i, minlength=n)[i].float().reciprocal()

    def pairing(limit):
        gamma = edge_pairing(u, u, weights, i, j.flatten(), rows, None, False, limit)
        (gradient,) = torch.autograd.grad(gamma.sum(), u)
        return gamma.detach(), gradient

    grouped = measure("grouped products", lambda: pairing(1024**2))
    full = measure("all outer products", lambda: pairing(None))
    torch.testing.assert_close(grouped, full, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    main()

"""Compare native and fused kNN. Run python -m benchmarks.keops_neighbours."""

from time import perf_counter

import torch

from benchmarks.torch_geometry import measure
from diffusion_geometry.core import knn_graph


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(torch.__version__, device, torch.get_num_threads(), "CPU threads")
    torch.manual_seed(42)
    for n in (4096, 8192):
        x = torch.randn(n, 3, device=device, requires_grad=True)
        if n == 4096:
            # Include the import and any JIT compilation in this first call.
            if x.is_cuda:
                torch.cuda.synchronize()
            start = perf_counter()
            knn_graph(x, 16, backend="keops")
            if x.is_cuda:
                torch.cuda.synchronize()
            print(f"First KeOps call: {perf_counter() - start:.3f} s")
        native, _ = measure(f"{n} native", lambda: knn_graph(x, 16))
        fused, _ = measure(f"{n} KeOps", lambda: knn_graph(x, 16, backend="keops"))
        # Equal distances can appear in a different order for tied neighbours.
        torch.testing.assert_close(native, fused)


if __name__ == "__main__":
    main()

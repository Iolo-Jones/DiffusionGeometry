"""The optional KeOps search changes only the discrete neighbour selection."""

import pytest

from diffusion_geometry import DiffusionGeometry
from diffusion_geometry.core import knn_graph

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("k", [1, 8])
def test_search_and_training_loss(device, k):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    pytest.importorskip("pykeops.torch")
    torch.manual_seed(131)
    x = torch.randn(3, 64, device=device, dtype=torch.float64).T.requires_grad_()
    x0 = x.detach()
    native = knn_graph(x0, k)
    fused = knn_graph(x0, k, backend="keops")
    torch.testing.assert_close(fused, native)
    if k == 1:
        return

    def objective(backend):
        geometry = DiffusionGeometry.from_point_cloud(
            x, knn_kernel=k, knn_backend=backend, fixed_bandwidth=0.8, function_basis=x
        )
        loss = geometry.laplacian(0).weak.trace()
        return loss, torch.autograd.grad(loss, x)[0]

    torch.testing.assert_close(objective("native"), objective("keops"))


def test_invalid_search_options():
    x = torch.ones(8, 2)
    with pytest.raises(ValueError, match="knn_backend"):
        knn_graph(x, 2, backend="unknown")
    with pytest.raises(ValueError, match="knn_block_size"):
        knn_graph(x, 2, backend="keops", block_size=8)
    with pytest.raises(ValueError, match="NumPy"):
        knn_graph(x.numpy(), 2, backend="keops")

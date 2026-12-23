"""KeOps and the native GPU search find the same neighbours."""

import pytest

from diffusion_geometry.core.diffusion import neighbours

torch = pytest.importorskip("torch")
pytest.importorskip("pykeops")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("k", [1, 8])
def test_searches_agree(k, monkeypatch):
    torch.manual_seed(131)
    # A transpose is not contiguous in memory.
    x = torch.randn(5, 64, device="cuda", dtype=torch.float64).T
    native = neighbours.knn_graph(x, k)
    monkeypatch.setattr(neighbours, "LARGE", 0)
    monkeypatch.setattr(neighbours, "_gpu_search", None)
    torch.testing.assert_close(neighbours.knn_graph(x, k), native)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_search_works_when_keops_does_not(monkeypatch):
    import pykeops.torch

    x = torch.randn(64, 5, device="cuda")
    native = neighbours.knn_graph(x, 8)
    monkeypatch.setattr(neighbours, "LARGE", 0)
    monkeypatch.setattr(pykeops.torch, "LazyTensor", None)
    with pytest.warns(UserWarning, match="KeOps"):
        torch.testing.assert_close(neighbours.knn_graph(x, 8), native)

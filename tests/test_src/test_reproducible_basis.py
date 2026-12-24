import numpy as np
import pytest
from scipy import sparse

from diffusion_geometry import DiffusionGeometry
from diffusion_geometry.core import knn_graph, markov_chain
from diffusion_geometry.core.diffusion.diffusion_process import (
    build_symmetric_kernel_matrix,
    compute_eigenfunction_basis,
)


def noisy_circle(n=1200, seed=1):
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0, 2 * np.pi, n)
    return np.c_[np.cos(theta), np.sin(theta)] + 0.05 * rng.normal(size=(n, 2))


def test_same_data_gives_same_spectra():
    # Rebuilding from the same points must give the same trial basis, so
    # function and 1-form spectra agree to rounding error.
    data = noisy_circle()
    spectra = []
    for _ in range(2):
        dg = DiffusionGeometry.from_point_cloud(data, n_function_basis=40)
        functions = dg.laplacian(0).spectrum(eigvals_only=True)
        forms = dg.laplacian(1).spectrum(eigvals_only=True)
        spectra.append(np.r_[functions[:10], forms[:10]])
    assert np.allclose(spectra[0], spectra[1], rtol=1e-8, atol=1e-10)


def check_basis(K, degrees, count):
    """Compare with a dense solve, and return the eigenvalues found."""
    basis = compute_eigenfunction_basis(K, degrees, count)
    scale = degrees**-0.5
    exact = np.linalg.eigvalsh(scale[:, None] * K.toarray() * scale)[::-1][:count]
    measure = degrees / degrees.sum()
    np.testing.assert_allclose((basis.T * measure) @ basis, np.eye(count), atol=1e-7)
    found = np.einsum("pi,pi->i", basis, K @ basis) / degrees.sum()
    np.testing.assert_allclose(found, exact, atol=1e-9)
    return found


# Lanczos iteration alone misses copies of a repeated eigenvalue.
@pytest.mark.parametrize("parts, count", [(1, 30), (12, 30), (30, 30), (40, 30), (3, 200)])
def test_every_cluster_has_a_zero_mode(parts, count):
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(size=(1200 // parts, 2)) + 1e3 * i for i in range(parts)])
    distances, neighbours = knn_graph(x, 16)
    kernel, _ = markov_chain(distances, neighbours)
    found = check_basis(*build_symmetric_kernel_matrix(kernel, neighbours), count)
    assert (found > 1 - 1e-9).sum() == min(parts, count)


def test_clusters_joined_by_tiny_weights():
    rng = np.random.default_rng(0)
    x = rng.uniform(-0.5, 0.5, (1200, 2)) * [0.6, 1] + np.stack((np.arange(1200) // 60, np.zeros(1200)), 1)
    distances, neighbours = knn_graph(x, 32)
    kernel, _ = markov_chain(distances, neighbours, fixed_bandwidth=0.08)
    found = check_basis(*build_symmetric_kernel_matrix(kernel, neighbours), 50)
    assert (found > 1 - 1e-6).sum() == 20


def test_weakly_attached_vertex_is_not_a_cluster():
    n = 1200
    K = sparse.random(n, n, 0.01, random_state=0)
    K = (K + K.T + sparse.eye(n)).tolil()
    K[-1], K[:, -1] = 0, 0
    K[0, -1] = K[-1, 0] = 1e-32
    K = K.tocsr()
    basis = compute_eigenfunction_basis(K, np.asarray(K.sum(1)).ravel(), 3)
    np.testing.assert_allclose(basis[:, 0], 1, atol=1e-8)


def test_basis_needs_positive_degrees():
    with pytest.raises(ValueError, match="positive sum"):
        compute_eigenfunction_basis(sparse.csr_matrix(np.diag([1.0, 0])), np.array([1.0, 0]), 1)

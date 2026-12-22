import numpy as np

from diffusion_geometry import DiffusionGeometry


def noisy_circle(n=600, seed=1):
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

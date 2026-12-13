"""Small graph calculations with independently known answers."""

import numpy as np

from diffusion_geometry import DiffusionGeometry


# Edge columns are (neighbour, centre). Both directions of each edge occur.
PATH = np.array([[0, 1, 1, 2], [1, 0, 2, 1]])


def test_degree_weighted_path_energy_and_spectrum():
    graph = DiffusionGeometry.from_edges(PATH, measure="legacy")
    np.testing.assert_array_equal(graph.measure, [1, 2, 1])
    f = np.arange(3.0)
    # Every step changes f by one in absolute value.
    np.testing.assert_allclose(graph.triple.cdc(f, f), np.full(3, 0.5))
    laplacian = graph.laplacian(0)
    differences = np.array([[-1, 1, 0], [0, -1, 1]])
    np.testing.assert_allclose(laplacian.weak, differences.T @ differences)
    np.testing.assert_allclose(
        laplacian.spectrum(eigvals_only=True), [0, 1, 2], atol=1e-12
    )


def test_redundant_trials_preserve_a_two_fibre_projection():
    # The first two vertices are indistinguishable to this trial family.
    fibres = np.eye(2)[[0, 0, 1]]
    basis = np.column_stack((fibres, fibres[:, 0]))
    graph = DiffusionGeometry.from_edges(PATH, function_basis=basis, measure="legacy")
    fitted = graph.function(np.array([0.0, 3.0, 5.0]))
    # Degree weights give (0 + 2 * 3) / 3 on the first fibre.
    np.testing.assert_allclose(fitted.to_pointwise_basis(), [2, 2, 5])
    assert graph.function_space.orthonormal_basis.shape == (3, 2)


def test_uniform_path_energy_and_spectrum():
    graph = DiffusionGeometry.from_edges(PATH)
    np.testing.assert_allclose(graph.measure, 1 / 3)
    # Each edge contributes half the sum of the two directed masses.
    # Here (1/3 + 1/6) / 2 = 1/4, while the mass matrix is I/3.
    differences = np.array([[-1, 1, 0], [0, -1, 1]])
    laplacian = graph.laplacian(0)
    np.testing.assert_allclose(laplacian.weak, differences.T @ differences / 4)
    np.testing.assert_allclose(
        laplacian.spectrum(eigvals_only=True), [0, 0.75, 2.25], atol=1e-12
    )

"""Compare the five lowest weak eigenvalues on a path with 80 vertices."""

import numpy as np

from diffusion_geometry import DiffusionGeometry


def compare(measure):
    vertices = np.arange(79)
    forward = np.array([vertices, vertices + 1])
    edges = np.column_stack((forward, forward[::-1]))
    path = DiffusionGeometry.from_edges(edges, measure=measure)
    laplacian = path.laplacian(0)
    reference = laplacian.spectrum(eigvals_only=True)[:5]
    for shift in (1e-6, 0.01, 1., 100.):
        values = laplacian.shifted_resolvent(shift=shift).spectrum(5, eigvals_only=True)
        print(measure, shift, np.max(np.abs(values - reference)))


if __name__ == "__main__":
    print("measure shift max_eigenvalue_error")
    compare("uniform")
    compare("degree")

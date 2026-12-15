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
        values, _, info = laplacian.spectrum(
            method="shift_invert", shift=shift, k=5, return_info=True
        )
        error = np.max(np.abs(values - reference))
        print(measure, shift, error, np.max(info["projected_residual"]))


if __name__ == "__main__":
    print("measure shift max_eigenvalue_error projected_residual")
    compare("uniform")
    compare("degree")

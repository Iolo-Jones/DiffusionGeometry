# Diffusion Geometry

**Data-driven calculus, geometry, and topology on point clouds.**

Diffusion Geometry is a Python framework for computing differential geometry on discrete data. By reformulating calculus in terms of **heat diffusion**, this package allows you to perform robust geometric analysis on noisy point clouds, graphs, and non-manifold singularities without requiring a mesh.

This software implements the methods described in the paper *Computing Diffusion Geometry* (Jones & Lanners, 2026).

<!-- ## Key Features

*   **Vector Calculus**: Compute gradients, divergence, and Laplacians on raw data.
*   **Riemannian Geometry**: Estimate geodesic distances, metrics, and curvature directly from point clouds.
*   **Topological Data Analysis**: Compute de Rham cohomology, circular coordinates, and perform Morse Theory analysis orders of magnitude faster than persistent homology.
*   **Mesh-Free PDEs**: Solve Heat, Wave, and Geodesic Distance equations.
*   **Visualisation**: Interactive 3D plotting for scalar fields, vector fields, and forms. -->

## Installation

```bash
pip install -e .
```

### Dependencies

- **numpy**: Numerical computing.
- **scipy**: Scientific computing and sparse matrices.
- **opt_einsum**: Optimized Einstein summation.
- **scikit-learn**: Nearest neighbor search and utilities.
- **pytest**: (Optional) For running tests.

## Quick Start

Estimate the gradient of height on a sampled circle. A point has weight
1/n in integrals by default. See [the migration notes](CHANGELOG.md)
for the previous convention and an example where the spectrum changes.

```python
import numpy as np
from diffusion_geometry import DiffusionGeometry

t = np.arange(64) * (2 * np.pi / 64)
points = np.column_stack((np.cos(t), np.sin(t)))
model = DiffusionGeometry.from_point_cloud(
    points, knn_kernel=11, n_function_basis=21, fixed_bandwidth=0.25
)
height = model.function(points[:, 1])
gradient = height.grad()
laplacian = model.laplacian(0)
values, modes, info = laplacian.spectrum(
    method="shift_invert", shift=0.1, k=3, return_info=True
)
print(values, info["projected_residual"])
```

The positive shift makes a solve possible even when constants have zero
energy. It is removed from the reported eigenvalues. Reuse
`laplacian.shifted_resolvent(shift=0.1)` to solve several right sides.
The default `spectrum()` still returns the full direct spectrum on the
retained trials. The shifted method checks that energy vanishes on null
trials. If this fails, a direct calculation depends on which representatives
you keep. Tiny or nearly complete shifted spectra use dense diagonalisation.

## A measurement on a path

Suppose a sensor reports the same value at the first two vertices of a path.
An index map describes which sensor each vertex reads. Its pullback repeats
a reading, while its fibre average combines measurements at vertices that
share a sensor.

```python
import numpy as np
from scipy.sparse import csr_matrix
from diffusion_geometry import DiffusionGeometry, Function, IndexMap, SparseWalk

edges = np.array([[0, 1, 1, 2], [1, 0, 2, 1]])
path = DiffusionGeometry.from_edges(edges)
sensors = DiffusionGeometry.from_edges(np.array([[0, 1], [1, 0]]))
mapping = IndexMap(path, sensors, [0, 0, 1])
values = mapping.pullback([4., 7.])
np.testing.assert_allclose(values, [4., 4., 7.])
np.testing.assert_allclose(mapping.fibre_average(values), [4., 7.])

# At the middle vertex a random step changes the reading by 0 or 3.
adjacency = csr_matrix([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
walk = SparseWalk(adjacency, adjacency=True)
np.testing.assert_allclose(walk.gamma(values, values, rows=[1]), [2.25])

# Fit the same observations with two different Gram solvers.
fit = Function.from_pointwise_basis(values, path, method="cutoff", cutoff=1e-5)
ridge = Function.from_pointwise_basis(values, path, method="tikhonov", alpha=0.01)
np.testing.assert_allclose(fit.to_pointwise_basis(), values)
```

The sparse calculation uses half the expected squared increment. It needs
only a row of the transition matrix and the readings on its neighbourhood.
The map and walk accept arrays with the point axis first. Function fitting
accepts batches with the point axis last. Cutoff discards weakly represented
directions, while Tikhonov shrinks fitted coefficients. Neither option
changes the walk. The walk also supplies `generator(f)` and
`gamma2(f, rows=[1])` for scalar functions. The latter uses two steps
from the chosen vertices.

## Reference

If you use this software in your research, please cite:

```bibtex
@article{jones2026computing,
  title={Computing Diffusion Geometry},
  author={Jones, Iolo and Lanners, David},
  journal={arXiv preprint arXiv:2602.06006},
  year={2026}
}

@article{jones2024diffusion,
  title={Diffusion Geometry},
  author={Jones, Iolo},
  journal={arXiv preprint arXiv:2405.10858},
  year={2024}
}
```

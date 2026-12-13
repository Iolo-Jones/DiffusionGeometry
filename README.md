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

Compute the gradient of a function on a noisy point cloud:

```python
import numpy as np
import diffusion_geometry as dg

# 1. Load Data (e.g., a noisy torus)
# shape: (n_points, 3)
points = np.load("torus_points.npy")
values = points[:, 2]  # Scalar signal (e.g., height)

# 2. Initialize Geometry
model = dg.DiffusionGeometry.from_point_cloud(points)

# 3. Create a Function
f = model.function(values)

# 4. Compute Calculus Operations
grad_f = f.grad()            # Returns a VectorField
laplacian_f = f.laplacian()  # Returns a Function

# 5. Spectra of geometric Laplacians (on 1-forms / vector fields)
hodge_eigenvalues, hodge_eigenvectors = model.laplacian(1).spectrum()

connection_laplacian = model.levi_civita.adjoint @ model.levi_civita
connection_eigenvalues, connection_eigenvectors = connection_laplacian.spectrum()
```

<!-- ## Core Concepts

The core idea is to avoid the "Manifold Hypothesis" and instead use the **Carré du Champ** operator ($\Gamma$) derived from a diffusion process.

1. **Heat Kernel**: We construct a graph where edges represent the probability of heat diffusion between points.
2. **Markov Chain**: This graph defines a random walk (Markov chain) on the data.
3. **Carré du Champ**: We use the covariance of the random walk to estimate the local geometry (metric).
4. **Calculus**: All geometric objects (gradients, curvature, topology) are computed statistically from this operator. -->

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
changes the walk.

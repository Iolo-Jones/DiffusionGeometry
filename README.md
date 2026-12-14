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
smoothed = laplacian.heat_flow(time=0.5)(height)
constant_part = laplacian.harmonic_projection(tol=1e-8)(height)
```

The positive shift makes a solve possible even when constants have zero
energy. It is removed from the reported eigenvalues. Reuse
`laplacian.shifted_resolvent(shift=0.1)` to solve several right sides.
The default `spectrum()` still returns the full direct spectrum on the
retained trials. The shifted method checks that energy vanishes on null
trials. If this fails, a direct calculation depends on which representatives
you keep. Tiny or nearly complete shifted spectra use dense diagonalisation.

Heat flow and harmonic projection share a full dense eigendecomposition.
Use them on manageable trial spaces. Choose the absolute harmonic tolerance
in a gap above the near-zero cluster. Without such a gap the inferred
dimension can be unstable.

## When a graph is the geometry

For a reversible walk, `GraphComplex` keeps a separate value for each
direction of an edge. Its differential uses only triangles. A trip around
a triangle measures circulation, while a gradient always has zero
circulation.

```python
import numpy as np
from scipy.sparse import csr_matrix
from diffusion_geometry import GraphComplex

triangle = GraphComplex.from_adjacency(csr_matrix([
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 0],
]))
gradient = triangle.d(0) @ np.array([0., 1., 4.])
np.testing.assert_allclose(triangle.d(1) @ gradient, 0)
circulation = np.array([1., -1., -1., 1., 1., -1.])
np.testing.assert_allclose(triangle.d(1) @ circulation, [6., 6., 6.])
```

The two directions occur consecutively in `triangle.directed_edges`.
Each of the three base vertices records twice the oriented circulation.
Symmetric edge fields are harmonic. Use `triangle.split_edges(field)`
to separate them before interpreting harmonic dimension topologically.
The complex ends in degree two. Its degree weights come from the reversible
walk. For symmetric adjacency the vertex weights are normalised degrees,
with a unit holding step for each isolate.

Why distinguish this from a weak fit? On a path 0–1–2, the expression
`e₀ de₂` vanishes on all edges because vertices 0 and 2 are never
neighbours. Its formal derivative can still detect both neighbours
of vertex 1. With degree probabilities, the resulting formal energy
is 1/32. The triangle differential instead assigns the zero field
zero energy. Use the weak formulation when modelling given trial
expressions and the graph complex when only the edge values are given.

A map on vertices pulls back all three degrees when it sends each edge
to an edge or a point. For example, swapping the first two vertices of
the triangle reverses orientation. The signed pullback exchanges the two
base vertices and changes the sign of all three components.

```python
import numpy as np
from scipy.sparse import csr_matrix
from diffusion_geometry import GraphComplex

triangle = GraphComplex.from_adjacency(csr_matrix(np.ones((3, 3)) - np.eye(3)))
functions, edges, faces = triangle.pullback_matrices(triangle, [1, 0, 2])
np.testing.assert_array_equal(faces @ [2, 3, 4], [-3, -2, -4])
assert (triangle.d(0) @ functions - edges @ triangle.d(0)).nnz == 0
assert (triangle.d(1) @ edges - faces @ triangle.d(1)).nnz == 0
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
values = mapping.pullback_values([4., 7.])
np.testing.assert_allclose(values, [4., 4., 7.])
np.testing.assert_allclose(mapping.fibre_average(values), [4., 7.])

# A fitted function also has coefficients in the path basis.
fitted = mapping.function_pullback()(sensors.function(np.array([4., 7.])))
np.testing.assert_allclose(fitted.to_pointwise_basis(), values)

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

## A velocity along a map

Include a segment in the bottom edge of a square. A vertical covector
has positive length everywhere along that edge, but a traveller confined
to the edge cannot detect it. The two ranks below distinguish the
ambient directions from those that remain after pullback.

```python
import numpy as np
from diffusion_geometry import DiffusionGeometry, IndexMap

segment = DiffusionGeometry.from_edges(
    [[0, 1], [1, 0]], immersion_coords=np.array([[0.], [1.]])
)
cycle = np.array([[0, 1, 2, 3], [1, 2, 3, 0]])
square = DiffusionGeometry.from_edges(
    np.column_stack((cycle, cycle[::-1])),
    immersion_coords=np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
)
inclusion = IndexMap(segment, square, [0, 1])
ambient, pulled = inclusion.along.frame_ranks()
np.testing.assert_array_equal(ambient, [2, 2])
np.testing.assert_array_equal(pulled, [1, 1])
v = segment.vector_field_space.wrap(np.array([2., 4.]))
np.testing.assert_allclose(inclusion.differential(v), [[1, 0], [2, 0]])
```

- `differential(v)` reports a target velocity at each source point.
  `pushforward_field(v)` uses the weighted adjoint to return a single fitted
  vector field on the target. It combines contributions from preimages.
- `form_pullback(k)` projects k-forms onto source trials. For example,
  swapping x and y reverses the sign of dx ∧ dy. Use `tensor_pullback()`
  for a covariant two-tensor and `tensor_pullback(symmetric=True)` for
  its symmetric counterpart. A general map has no inverse differential
  with which to pull a vector back.
- `compression_bound()` measures concentration of mass. The trial
  version tests only the sampled function span. `edge_stretch_bound`
  compares lengths on two uncentred walks. A forbidden edge gives
  infinite stretch even with finite compression.
- `along.stretch_bound()` and `along.immersion_bound()` use the selected
  frames and trials. An incomplete frame can miss directions. These are
  finite calculations and give no continuum convergence guarantee.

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

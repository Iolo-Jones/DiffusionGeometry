# Diffusion Geometry

**Data-driven calculus, geometry, and topology on point clouds.**

Diffusion Geometry is a Python framework for computing differential geometry on discrete data. By reformulating calculus in terms of **heat diffusion**, this package allows you to perform robust geometric analysis on noisy point clouds, graphs, and non-manifold singularities without requiring a mesh.

This software implements the methods described in the paper *Computing Diffusion Geometry* (Jones & Lanners, 2026).

**New in 0.2:** faster operators, PyTorch with GPUs and gradients, curvature, and maps
between samples. Some defaults have changed, so read the [release notes](CHANGELOG.md)
before upgrading.

## Installation

From the root of this repository, with Python 3.10 or later:

```bash
pip install -e .
```

This installs numpy, scipy, scikit-learn, opt_einsum and threadpoolctl. Add an extra for more:

| Extra | Gives you |
|---|---|
| `pip install -e ".[plot]"` | Interactive figures with plotly, in `diffusion_geometry.visualisation` |
| `pip install -e ".[torch]"` | GPUs and gradients, see [TORCH.md](TORCH.md) |
| `pip install -e ".[keops]"` | Faster exact neighbour search on large point clouds |
| `pip install -e ".[test]"` | The test suite, run with `pytest` |

## Quick Start

```python
import numpy as np
from diffusion_geometry import DiffusionGeometry

# 2000 random points on a torus, shape (n, 3)
u, v = np.random.default_rng(0).uniform(0, 2 * np.pi, (2, 2000))
points = np.stack(
    ((2 + np.cos(v)) * np.cos(u), (2 + np.cos(v)) * np.sin(u), np.sin(v)), axis=1
)

dg = DiffusionGeometry.from_point_cloud(points)

f = dg.function(points[:, 2])  # the height of each point
gradient = f.grad()  # a VectorField
arrows = gradient.to_ambient()  # its value at each point, shape (n, 3)
laplacian = f.laplacian()  # a Function

# Low eigenvalues of the Hodge Laplacian on 1-forms
eigenvalues, forms = dg.laplacian(1).spectrum()
```

## Where to read next

1. The [introductory notebooks](intro_notebooks), in order, explain functions, vector
   fields, forms, metrics and operators.
2. [diffusion_geometry.py](diffusion_geometry/core/geometry/diffusion_geometry.py) has the
   class `DiffusionGeometry`. Its constructors and operators are the main interface.
3. [tensors](diffusion_geometry/tensors) has one file for each kind of field, and
   [differential_operators](diffusion_geometry/operators/differential_operators) one for
   each formula.
4. [methods](methods) has applications (curvature, geodesics and differential equations),
   and [figures](figures) the notebooks for the paper. Neither is installed with the package.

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

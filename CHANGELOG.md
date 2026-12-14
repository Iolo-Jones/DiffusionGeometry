# Changes for 0.2.0 (unreleased)

## Integration weights

All six geometry constructors give each point mass 1/n by default.
The kernel still determines the chance of each step. A separate measure
determines how much each starting point contributes to an integral.

```python
import numpy as np
from diffusion_geometry import DiffusionGeometry

edges = np.array([[0, 1, 1, 2], [1, 0, 2, 1]])
uniform = DiffusionGeometry.from_edges(edges)
previous = DiffusionGeometry.from_edges(edges, measure="legacy")
custom = DiffusionGeometry.from_edges(edges, measure=[1., 2., 1.])
for graph, expected in [(uniform, [0, .75, 2.25]), (previous, [0, 1, 2])]:
    np.testing.assert_allclose(graph.laplacian(0).spectrum(eigvals_only=True),
                               expected, atol=1e-12)
```

The old path weights [1, 2, 1] count the middle vertex twice. They make
the walk reversible. Uniform mass gives a different weak Laplacian.
You can request the previous weights with `measure="legacy"` on any
constructor. For kNN this uses normalised degrees of the symmetrised
kernel. Graph kernels and sparse matrices use normalised source sums.
Edge lists use raw incoming degrees. Stationarity is a separate condition.
Explicit nonnegative arrays keep their scale. Zero weights can give null
directions, and the absolute Gram cutoff depends on the scale of the weights.

Bandlimiting now uses a weighted orthogonal projection even when trial
columns overlap. A fit on the first few columns uses their own Gram matrix.
These corrections apply with legacy weights too.

## Numerical choices

- Use `Function.from_pointwise_basis` with `method="tikhonov"` and positive
  `alpha` for a ridge fit. Cutoff remains the default. Neither option
  selects a kernel smoothing method.
- Use `spectrum(method="shift_invert", k=5, shift=0.1)` on a nonnegative
  Hermitian weak operator with at least five retained trials. The solver
  reports modes in ascending order. Sparse weak matrices need diagonal mass.
- Use `SparseWalk` for local pairings without a global basis and `IndexMap`
  for pointwise maps of finite samples.

## Graphs and maps

- The graph edge-list calculation now bounds the size of temporary outer
  products and promotes unsigned values before taking differences.
  Run `python -m benchmarks.graph_pairing` for the memory comparison.
- `GraphComplex` implements a reversible triangle complex through degree
  two with sparse differentials, weighted adjoints and signed pullbacks.
- `IndexMap` also transports generated one-forms and fields. Its differential
  keeps one target velocity per source point. Its pushforward produces a
  field on the target.
- `harmonic_projection(tol=...)` and `heat_flow(time=...)` return operators
  on the retained trials and require a full dense spectrum.

## Reproducing the fit comparison

Run `python -m benchmarks.gram_ablation` in the checkout. The script reuses
one noisy sample and one held-out sample across 35 fits. For the nearly
dependent basis at seed 42, rounded results at a parameter of 10⁻⁸ times
the largest Gram eigenvalue were

| Fit | Effective dimension | Coefficient norm | Held-out RMSE |
| --- | ---: | ---: | ---: |
| Direct | 7 | 5883 | 0.01918 |
| Cutoff | 6 | 0.670 | 0.01739 |
| Tikhonov | 6.00007 | 0.798 | 0.01739 |

Both filters stabilise this example. The comparison depends on column
scaling and noise. The script also includes orthogonal, repeated and
rescaled trials.

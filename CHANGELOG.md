# Version 0.2.0

- [Upgrading from 0.1](#upgrading-from-01): what can change your results or your code
- [Corrections](#corrections)
- [Speed and memory](#speed-and-memory), and [PyTorch](#pytorch)
- New calculations: [curvature](#curvature-from-the-immersion), [fits](#fitting-a-function-from-samples),
  [lowest frequencies](#lowest-frequencies), [maps](#maps-between-samples), [graphs](#calculus-on-graphs)
- [Choosing the basis for forms](#choosing-the-basis-for-forms), before you count harmonic forms

## Upgrading from 0.1

### Each point has mass 1/n

Integrals now give every observation the same mass. This changes weak operators
even when the random walk stays the same. To recover the earlier weights:

| Geometry built from | Pass | Mass of each point |
|---|---|---|
| Edge lists | `measure="degree"` | Its incoming degree |
| Point clouds, kNN graphs and kNN kernels | `measure="kernel"` | Its share of the symmetrised kernel degree |
| Graph kernels and sparse matrices | `measure="kernel"` | Its share of the kernel column sums |

On a path of three vertices, for example, the middle vertex used to count twice:

```python
import numpy as np
from diffusion_geometry import DiffusionGeometry

edges = np.array([[0, 1, 1, 2], [1, 0, 2, 1]])
uniform = DiffusionGeometry.from_edges(edges)
degree = DiffusionGeometry.from_edges(edges, measure="degree")
for path, expected in [(uniform, [0, .75, 2.25]), (degree, [0, 1, 2])]:
    spectrum = path.laplacian(0).spectrum(eigvals_only=True)
    np.testing.assert_allclose(spectrum, expected, atol=1e-12)
```

You can also pass an array of nonnegative masses. They are not normalised, so
their scale affects which Gram eigenvalues pass the cutoff `rcond`.

### Orientation of 2-forms and 3-forms

`to_ambient()` gives dx ∧ dy the matrix with +1 in entry (0, 1). The sign used to
be reversed in degrees 2 and 3, and second minus signs in the plots and in
`hodge_star_2_form` hid this. All are gone, so *(dx ∧ dy) is 1 in two dimensions
and dz in three.

An anticlockwise vortex α has a positive dα, drawn in red, and a clockwise one is
blue. In three dimensions each disk is red on the side from which the form turns
anticlockwise and blue on the other. If you pass your own matrices to
`hodge_star_2_form` or a plot, remove any minus sign that made up for the old
convention.

### Trial functions

- The default basis is now the same every time you build a geometry. The solver
  used to start at random and stop early, so the lowest Hodge eigenvalues of an
  annulus with 4000 points could differ by 40–70% between runs.
- Trial functions are ordered by energy 1 − λ, where λ is their eigenvalue under
  the walk. An oscillating function with a large negative λ no longer comes first.

### Renamed or changed

- Python 3.10 or later is required.
- Constructors raise a `TypeError` for options they do not know. They used to ignore
  them, so `from_point_cloud(x, n0=100)` silently gave the default 50 functions.
- Constructors pass on the options of each step, and choose a measure with
  `integration_weights`. These replace `SymmetricKernelConstructor`.
- `Form(space, coeffs)` takes its degree from the space. All tensors share this
  constructor, and no longer have a `rank`.
- NumPy functions such as `np.add(array, tensor)` no longer accept `where` or `out`.
- The unused `hessian_operator`, `hessian_02_weak`, `levi_civita_11_weak` and
  `regularise_bandlimit` are gone.
- Import tensors from `diffusion_geometry` or `diffusion_geometry.tensors`. Each kind now
  has one file, so paths like `diffusion_geometry.tensors.functions.function` are gone.
- Tensor spaces no longer have a `metric`, an array of n times the square of the space's
  dimension. Use `space.metric_apply(a, b)` for the pointwise metric of two tensors. The
  functions `metric` and `gram` in `diffusion_geometry.tensors` are gone. Use `space.gram`.
- `cache.hessian_functions` holds each pair of coordinates i ≤ j once.
- `overpic_labels`, `plot_ellipsoids`, `plot_hessian_eig_lines` and `plot_heatmap_2d` moved
  from `visualisation` to [figures/paper_plots.py](figures/paper_plots.py), with the figures
  that use them.
- `compound_matrix(gamma, k)` replaces `gamma_compound(gamma, k)[1]`, and
  `cache.gamma_coords_compound(k)` returns only the determinants.
- A custom tensor space defines `components(fields)` instead of `cdc_components`,
  which you can still read.
- A custom carré du champ function takes an optional argument `rows`, the points at
  which to evaluate it.

## Corrections

- With many separate clusters, the default basis missed some of the functions that are
  constant on each one. It found 4 of 20 in 0.1. It now finds them all, so the zero
  eigenvalues of the Laplacian count the clusters, up to the size of the basis.
- `solve_differential_operator` in `methods/pde.py` was right only at time 0. Heat
  flow on a square was 36% off at t = 0.2, and the wave equation much further.
- `methods/geodesics.py` works again, and so does its option `reg=True`.
- The automatic bandwidth depended on the units of the data. Shrinking a torus by
  100 made its first eigenvalue 200 times too small. Very dense samples were affected
  too. Other results move by about 1%.
- The Hessian of the coordinates had two axes swapped. This affected the Levi-Civita
  connection and its curvature. `sectional_curvature` is now positive on a sphere.
- The up-Laplacian on k-forms with k > 1 works when Γ is singular.
- Integer function bases gave wrong Laplacians on graphs.
- In more than 256 dimensions, derivatives of k-forms with k > 0 used the wrong
  components or raised an error.
- Pointwise metrics and pairings of a batch of tensors mixed up the points. They now
  agree with those of each tensor alone.
- `to_ambient()` of a (0,2)-tensor used smoothed immersion coordinates. It now uses the
  ambient coordinates, as for forms.
- Norms conjugate complex coefficients. The pointwise norm of i f was zero.
- Real spectra of operators that are not self-adjoint are sorted in increasing order. Some
  were sorted by absolute value.
- Subtracting unsigned integers from a function wrapped around.
- Elements of equal direct sums can be added.
- The inverse of a real operator is real, even if its eigenvalues are complex.
- Too many repeated points raise an error that explains the zero bandwidth.
- Neighbours in more than 8 dimensions lost accuracy far from the origin.
- Bandlimiting projects with the chosen weights, even when basis functions overlap.

## Speed and memory

Seconds for 10,000 points on a sphere, with 32 neighbours, 50 functions and 20
coefficients. The CPU runs used eight threads of an Intel Xeon Gold 6326.

| | 0.1 | 0.2, NumPy | 0.2, A10 GPU |
|---|---:|---:|---:|
| Build the geometry and its basis | 0.74 | 1.1 | 0.14 |
| Spectrum of the 1-form Laplacian | 1.68 | 0.059 | 0.027 |
| d and up-Laplacian on 2-forms | 2.09 | 0.062 | 0.034 |
| Hessian | 2.40 | 0.20 | 0.038 |
| Levi-Civita connection | 0.45 | 0.054 | 0.006 |

With NumPy, a third of the time to build goes on checking that the basis missed no
repeated eigenvalue.

The [benchmark](benchmarks/README.md#how-long-does-a-hodge-spectrum-take) compares
versions, numbers of CPUs and a GPU:

![Time for the spectrum of the Hodge Laplacian](benchmarks/hodge_spectrum.png)

A [second benchmark](benchmarks/README.md#how-does-it-scale-against-persistent-homology)
compares torch against ripser and alpha complexes on 1 to 32 cores and on GPUs, with bases of
eigenfunctions and polynomials. It goes up to 10,000,000 points, and to ten dimensions.

- **Threads.** NumPy shares blocks of points between as many threads as BLAS uses. Set
  `OMP_NUM_THREADS` to limit them, to at most the number of physical cores.
- **Memory.** A weak operator is a sum over the points. When its pointwise fields would
  take more than 1 GiB, we add it up over blocks of points, so memory no longer
  grows with n times the square of the basis.
- **Many dimensions.** A k-form in d dimensions has C(d, k) components. Reduce the
  dimension first, for example by principal component analysis, and pass the result:
  `from_point_cloud(x, immersion_coords=pca)`. The neighbours still use all of x. Coordinates
  that you pass are used as they are, while the default ones are smoothed by one
  step of the walk.

## PyTorch

Pass torch tensors to run the whole calculation on their device, with gradients.
NumPy users do not need torch. [TORCH.md](TORCH.md) has a training example.

## Curvature from the immersion

On a d-dimensional manifold, [methods/curvature.py](methods/curvature.py) computes the
scalar curvature from the second fundamental form and the Gauss equation, as in
[Manifold Diffusion Geometry](https://arxiv.org/abs/2411.04100):

```python
import numpy as np
from diffusion_geometry import DiffusionGeometry
from methods.curvature import scalar_curvature

x = np.random.default_rng(0).normal(size=(1000, 3))
sphere = x / np.linalg.norm(x, axis=1, keepdims=True)
S = scalar_curvature(DiffusionGeometry.from_point_cloud(sphere), 2)
print(np.median(S))  # 1.83, where the exact value is 2, twice the Gaussian curvature
```

It is separate from `DiffusionGeometry`, which does not assume that the data is a manifold
with a dimension. The folder `methods` is not installed with the package, so run this
from the root of the repository. `tangent_frame(dg, d)` and `second_fundamental_form(dg, d)`
give the tensors behind it.

Prefer it to `sectional_curvature` on random samples of an isometrically immersed
manifold. With 1000 points and 100 functions, the median error of the Gaussian curvature was

| | Unit sphere | Torus, −1 ≤ K ≤ 1/3 | Flat square |
|---|---:|---:|---:|
| `scalar_curvature(dg, 2) / 2` | 0.15 | 0.14 | 0.00 |
| `sectional_curvature` | 0.82 | 0.16 | 1.42 |

## Fitting a function from samples

When two basis functions nearly agree, a small change in the readings can change
the fitted coefficients a lot. The default fit still discards Gram eigenvalues at or
below 10⁻⁵. To shrink coefficients gradually instead, use
`Function.from_pointwise_basis(values, dg, alpha=0.01)` and choose
the penalty on held-out data. The [comparison](benchmarks/README.md#can-the-cutoff-recognise-noise)
shows when the cutoff helps and when it removes a useful signal.

## Lowest frequencies

`laplacian.shifted_resolvent(shift=0.1)` factors A + 0.1 I once for a Laplacian A.
Call the result on a field f to solve (A + 0.1 I)u = f. Its method `spectrum(5)` finds
the five lowest modes, including zero modes, and removes the shift from their
eigenvalues. If the weak matrix is sparse, it stays sparse. On a cycle of 3000 vertices
this found five modes in 0.3 s, and the full spectrum took 8 s. The operators of a
geometry are dense, so convert the weak matrix of a graph first:

```python
from scipy import sparse
from diffusion_geometry import LinearOperator

energy = sparse.csc_matrix(laplacian.weak)
laplacian = LinearOperator(laplacian.domain, laplacian.codomain, weak_matrix=energy)
```

`laplacian.heat_flow(time=...)` is the operator that smooths a field, and
`laplacian.harmonic_projection(tol=...)` keeps only the modes with eigenvalues near zero.
Choose the tolerance in a visible gap of the spectrum. Both compute a full dense
spectrum.

## Maps between samples

`IndexMap(source, target, indices)` is a map F between two samples, where point i goes
to `indices[i]`.

| To move | Use |
|---|---|
| Values of a function f back, as f ∘ F | `pullback_values(values)` |
| Coefficients of a function, k-form or 2-tensor back | `function_pullback()`, `form_pullback(k)`, `tensor_pullback()` |
| Values forward, averaged over each fibre | `fibre_average(values)` |
| Values forward, by the weighted adjoint | `pushforward_values(values)` |
| A vector field forward, with one velocity per source point | `differential(v)` |
| A vector field forward, fitted by one field on the target | `pushforward_field(v)` |

Fitting coefficients in the basis of the other sample can lose detail.

## Calculus on graphs

`SparseWalk` computes the generator, Γ and Γ₂ of a random walk directly on its
edges. For example, `walk.gamma(f, f, rows=[i])` uses only the neighbours of vertex i.

`GraphComplex` adds gradients, circulation around triangles and weighted Laplacians up
to degree two on a reversible graph. A gradient has zero circulation. Both directions
of an edge are stored, so separate the symmetric part with `split_edges` before
reading harmonic fields as cycles.

## Choosing the basis for forms

A sphere has no harmonic 1-forms, but two effects can make some appear. We took 3000
evenly spread points on the unit sphere and the 25 polynomials of degree up to 4. The
true eigenvalues start at 2.

- **Too many coefficients.** By default forms use as many functions as scalars do. The
  divergence of some forms then falls outside the basis, and its energy is missed.
  Eleven false eigenvalues appear at 0.28. They vanish with `n_coefficients=16`, the
  polynomials of degree up to 3. Choose `n_coefficients` well below `n_function_basis`.
- **Directions normal to the data.** The points of a curved surface vary a little in the
  normal direction, so Γ has a small eigenvalue there, here 0.002. The default cutoff
  `rcond=1e-5` keeps it, and one normal field has eigenvalue 0.003. It vanishes with
  `rcond=0.01`. Choose `rcond` between the small and large eigenvalues of the Gram matrix.

Shift-invert finds the same modes as a direct solve, so it does not remove false ones.

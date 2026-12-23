# Changes for 0.2.0

## Orientation of 2-forms and 3-forms

`to_ambient()` now gives dx ∧ dy the matrix with +1 in entry (0, 1). The sign
used to be reversed for forms of degree 2 and 3. The plots carried a second
minus sign that hid this, and so did `hodge_star_2_form`. Both are gone, so
`*(dx ∧ dy)` is 1 in two dimensions and dz in three.

An anticlockwise vortex α has a positive dα, drawn in red. A clockwise one is
blue. In three dimensions each disk is red on the side from which the form
turns anticlockwise and blue on the other. If your code calls
`hodge_star_2_form` or a plot on a matrix built by hand, remove any minus
sign that compensated for the old convention.

## PyTorch

Passing torch tensors runs the whole calculation on their device, with
gradients. NumPy users do not need torch. See [TORCH.md](TORCH.md).

## Speed

NumPy now shares blocks of points between threads, as many as BLAS uses.
Set `OMP_NUM_THREADS` to limit them, to at most the number of physical
cores. Weak operators integrate products over
the points first and combine the terms of a determinant afterwards.

`compound_matrix(gamma, k)` replaces `gamma_compound(gamma, k)[1]`. The k×k
submatrices are no longer formed, and `cache.gamma_coords_compound(k)`
returns the array of determinants instead of a tuple.

The up-Laplacian on k-forms with k > 1 no longer solves linear systems, so
it works when Γ is singular.

Neighbours come from a threaded tree in up to 8 dimensions and from brute force
above that. The automatic choice in scikit-learn could be 30 times slower.

The [benchmark](benchmarks/README.md#how-long-does-a-hodge-spectrum-take)
compares versions, CPUs and a GPU.

![Time for the spectrum of the Hodge Laplacian](benchmarks/hodge_spectrum.png)

Custom code may need two changes. Your own tensor space should define
`components(fields)` instead of `cdc_components`, which still reads the same.
Your own carré du champ function now also receives an optional argument `rows`,
the points at which to evaluate it.

Weak operators are sums over the points. When the pointwise fields take more
than 1 GiB, we compute them for one block of points at a time and add up the
matrices. Memory then no longer grows with n times the square of the basis.

A k-form in d dimensions has C(d, k) components. For data in many dimensions,
do a principal component analysis first and pass the result:
`from_point_cloud(x, immersion_coords=pca)`. The neighbours still use all of x.
Coordinates that you pass are used as they are, whereas the default ones are first
smoothed by one step of the walk.

## Choosing the basis for forms

When forms use as many functions as scalars do, which is the default, the
divergence of some forms falls outside the basis. Its energy is missed, and
the form looks nearly harmonic. On the unit sphere with 25 polynomials, eleven
false eigenvalues appear below 0.4, although the true ones start at 2. They
vanish with `n_coefficients=16`. Choose `n_coefficients` well below
`n_function_basis` before counting harmonic forms.

## Corrections

- The automatic bandwidth depended on the units of the data. Shrinking a torus
  by 100 made its first eigenvalue 200 times too small. Very dense samples were
  affected too. Other results move by about 1%.
- Integer function bases gave wrong Laplacians on graphs.
- Neighbours in more than 8 dimensions lost accuracy far from the origin.

## Reproducible trial basis

Building a geometry twice from the same points now gives the same trial
basis. The eigenfunction solver used to start from a random vector and stop
at a loose tolerance, so the lowest Hodge eigenvalues of a 4000-point annulus
could differ by 40–70% between runs. It now converges fully from a fixed
start. Building the basis takes about 15–50% longer.

## Changed default for integration

Each observation now contributes **1/n** to an integral. The walk still
chooses neighbours in the same way. This changes weak Laplacians even when
the transition matrix stays fixed.

For a path of three vertices the middle vertex used to count twice.
To reproduce that calculation, pass `measure="degree"`.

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

| To recover earlier weights | Pass | Each point receives |
|---|---|---|
| Edge lists | `measure="degree"` | Its incoming degree |
| Point clouds, kNN graphs and kNN kernels | `measure="kernel"` | Its share of the symmetrised kernel degree |
| Graph kernels and sparse matrices | `measure="kernel"` | Its share of the kernel column sums |

You can also supply an array of nonnegative masses. Its scale is preserved,
so rescaling it can change which Gram eigenvalues pass the cutoff.
Bandlimiting now projects with the chosen weights even when basis functions
overlap. See the [irregular sample comparison](benchmarks/README.md).

## Fitting a function from samples

When two basis functions nearly agree, a small change in the readings can
produce a large change in their fitted coefficients. The default fit still
discards Gram eigenvalues at or below 10⁻⁵. To shrink coefficients gradually,
use `Function.from_pointwise_basis(values, geometry, method="tikhonov", alpha=0.01)`.
Choose the penalty on held-out data. A fit using only the first few basis
functions now solves the smaller least-squares problem directly.

The [fit comparison](benchmarks/README.md) shows when the cutoff helps and
when it removes a useful signal. Check the scale of the basis before tuning.

## Finding the lowest frequencies

Use `laplacian.spectrum(method="shift_invert", k=5, shift=0.1)` to find
five low modes, including zero modes. The shift is removed from the
reported eigenvalues. This solver checks that two representations of the
same field give the same energy. Sparse inputs require diagonal mass.
Calling `spectrum()` still gives the direct spectrum on the retained basis.

The shift makes the solve stable when there are zero modes. It pays off on
large sparse matrices, while small dense ones solve faster directly. Both
methods return the same modes, so a shift cannot remove false harmonic forms.
For those, see the choice of basis above.

For small problems, `heat_flow(time=...)` smooths a field and
`harmonic_projection(tol=...)` keeps its near-zero modes. Both compute
a full dense spectrum. Choose the tolerance in a visible spectral gap.

## Local calculations on large graphs

`SparseWalk.gamma(f, f, rows=[i])` measures local variation using only the
neighbours of vertex i. `gamma2` needs two steps. On graphs
Γ is a stack of matrix products, as it is for nearest neighbours. Unsigned data
can now decrease along an edge.

## Circulation around triangles

`GraphComplex` computes gradients, circulation and weighted Laplacians on
a reversible graph through degree two. A gradient has zero circulation.
Both directions of an edge are stored, so separate the symmetric part
with `split_edges` before interpreting harmonic fields as cycles.

## Moving readings between samples

For a map F from sites to sensors, `IndexMap.pullback_values` evaluates
f ∘ F at every site. Use `function_pullback()` when you need coefficients
in the site basis. A projection can lose detail. In the other direction,
`fibre_average` averages site readings for each sensor and
`pushforward_values` gives the weighted adjoint.

## Moving forms, tensors and velocities

`form_pullback(k)` acts on k-forms and `tensor_pullback(symmetric=True)`
acts on symmetric covariant two-tensors. Omit the keyword for general
covariant two-tensors. A vector field goes in the other direction.
`differential(v)` keeps one velocity per source point, while
`pushforward_field(v)` fits a single field on the target.

## Ordering the trial functions

For the symmetric normalised walk, a transition eigenvalue λ corresponds
to energy 1 − λ. Both dense and iterative solves now start with the largest
λ. This matters when an oscillatory mode has a large negative eigenvalue.
The basis is orthonormal for the symmetrised degree probability measure.
On a disconnected graph the zero-energy space can have several dimensions.

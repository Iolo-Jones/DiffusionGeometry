# Diffusion geometry in a training loop

Install a [PyTorch build for your device](https://pytorch.org/get-started/locally/),
then run `python -m pip install -e '.[torch,test]'`. NumPy users can omit
the torch extra. Passing a real floating-point tensor selects its device
and precision. Use float32 or float64 and put all inputs on the same device.

## A loss on a moving point cloud

Suppose a model predicts coordinates x and we want a scalar observation
to vary slowly along the cloud. Fit the observations in a small basis
and minimise the Dirichlet energy of that fit.

```python
import torch
from diffusion_geometry import DiffusionGeometry, Function

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(512, 3, device=device, requires_grad=True)
observations = x.detach()[:, 0].sin()
optimizer = torch.optim.Adam([x], lr=1e-3)

for step in range(3):
    optimizer.zero_grad()
    basis = torch.cat((torch.ones_like(x[:, :1]), x), dim=1)
    dg = DiffusionGeometry.from_point_cloud(
        x, knn_kernel=256, fixed_bandwidth=0.5, function_basis=basis
    )
    f = Function.from_pointwise_basis(observations, dg, method="tikhonov", alpha=0.01)
    c = f.coeffs
    loss = c @ dg.laplacian(0).weak @ c
    loss.backward()
    optimizer.step()
```

With a fixed bandwidth, let the number of neighbours grow with the batch, for
example to half of it as here. A fixed number covers less and less of the kernel
as the points get denser, and the energy tends to zero. On the unit sphere with
bandwidth 0.5, 16 neighbours give 1.12 for a batch of 128 but 0.03 for 8192,
where the exact energy is 2. Half the batch gives 1.70 to 1.86. The automatic
bandwidth adapts to the neighbours, and gives 1.50 for every batch size.

The trial functions here are the constant and the three coordinates.
The weak matrix M has entries ∑ᵢ μᵢ Γᵢ(φₐ, φᵦ). Thus cᵀMc is the
energy itself. No inverse Gram matrix is needed to evaluate that
quadratic form. Rebuild the geometry on each forward pass when its inputs
change. Cached fields and operators belong to that pass.

For a fixed geometry and trainable observations, construct the geometry
once outside the loop. Each new function fit can then reuse its Gram inverse.

If the objective only needs the energy of one observed signal, it is
cheaper to skip the fit and the weak matrix entirely. For example,
`dg.measure @ dg.triple.cdc(signal, signal)` pairs the increments of a
length-n signal directly. Pass `n_function_basis=1` when building a point
cloud just for this calculation. The constant trial needs no eigensolve.

## Where the work goes

- The exact neighbour search uses a tree on the CPU for data on the CPU, and
  for at least 10,000 points in up to 4 dimensions on the GPU. Otherwise the
  GPU compares all pairs in row blocks. This takes quadratic time and a
  temporary distance table of at most about 64 MiB by default. Set
  `knn_block_size` in query rows to tune it. Pass precomputed
  neighbours and differentiable distances to `from_knn_graph` to reuse a
  graph or use another search engine.
- Gradients follow the selected distances. Neighbour identities and the
  interval picked by automatic bandwidth tuning are discrete. A fixed
  bandwidth can itself be a scalar tensor with gradients.
- Supplying an n × m `function_basis` bypasses the eigenproblem. With k
  neighbours, the weak function energy uses O(nkm) increments and an
  m × m output. Requesting `dg.cache.gamma_functions` explicitly stores
  all n local m × m pairings. Operators on forms use such fields too, but
  compute them in blocks of points once they would take more than 1 GiB.
- On the CPU, use at most one thread per physical core. SLURM may count each
  hardware thread as a CPU, so set `OMP_NUM_THREADS` to half of these. With all
  of them on a busy machine, the threads wait for each other and small problems
  can take many times longer.
- Eigenvalue problems with up to 512 unknowns are solved on the CPU, which is
  faster for a single small matrix even counting the transfer.
- High-degree monomials are nearly dependent, so `rcond` discards some of
  them. Orthonormalise such trials first, for example with
  `basis = torch.linalg.qr(monomials).Q * n**0.5`.
- Without supplied trials, a fixed kernel uses sparse Chebyshev subspace
  iteration when n ≥ 3m, after numbering nearby points consecutively so that
  the products read memory in order. It has no backward pass. A trainable
  kernel or a larger requested fraction of modes uses dense `eigh`, with quadratic
  storage and cubic time. Individual eigenvectors have unstable gradients
  near repeated eigenvalues and can give NaN gradients on disconnected
  graphs. Supply trials for large differentiable models. To learn a signal
  on a fixed graph, compute trials once with gradients disabled.
- `scalar_curvature` also differentiates eigenvectors, those of Γ(xᵢ, xⱼ). Two or more
  constant coordinates give it a repeated eigenvalue zero and NaN gradients, so
  leave such coordinates out.
- On graphs, `from_edges` defaults to vertex indicators for both coordinates
  and trials. Supply both `immersion_coords` and `function_basis` to avoid
  dense identity matrices. For local Γ and Γ₂ use `SparseWalk` with a
  sparse tensor and optional `rows`. Torch sparse support varies
  by device and release, particularly backward through sparse products.
- Direct spectra, heat flow and shifted solves act on dense retained trial
  spaces. On torch, requesting a subset of modes slices a dense spectrum.
  The SciPy backend also offers iterative shift-invert.

Run `python -m pytest -q tests/test_torch.py` for numerical comparisons
and gradient checks. CUDA cases run when available. Run
`python -m benchmarks.torch_geometry` for timings on your hardware.

## Optional KeOps neighbour search

Install `python -m pip install -e '.[keops]'` with a C++ compiler and,
for GPU execution, a compatible CUDA toolkit. Select the search explicitly
on a CPU or CUDA point cloud. If the first GPU call reports
`cannot find -lnvrtc`, add the toolkit to the compiler paths, for example
`LIBRARY_PATH=/usr/local/cuda/lib64 CPATH=/usr/local/cuda/include`.

```python
dg = DiffusionGeometry.from_point_cloud(
    x, knn_kernel=16, knn_backend="keops", fixed_bandwidth=0.5, function_basis=basis
)
```

KeOps reduces squared distances to the nearest indices as it computes
them. It avoids a full distance table and the Python query-block loop.
Torch then evaluates the selected distances so gradients reach the original
points. Ties can produce different neighbours. The search still evaluates
all pairs. For a fixed graph, reuse its indices instead of repeating search.

The first call can compile a kernel. Use `python -m benchmarks.keops_neighbours`
to measure the first call and subsequent calls separately. The native search
remains the default. KeOps is worth choosing on a GPU for tens of thousands of
points or more in over four dimensions. `knn_block_size` controls only native search.

# How sensitive are the results?

## Can the cutoff recognise noise?

Run `python -m benchmarks.fit_sensitivity` from the repository root.
Fit x + a cos(πx) in the basis 1, x, s cos(πx). Reducing s preserves the
span but makes the last direction small in the Gram matrix. Each of 40
seeds supplies the same 128 noisy observations to every method and 512
clean test points, uniform on [−1, 1]. Gaussian noise has standard deviation
0.2. The table gives mean test RMSE across seeds.

| a | s | Direct | Cutoff 10⁻⁵ | Cutoff 10⁻⁸ | Tikhonov 10⁻⁵ | Tikhonov 10⁻⁸ |
|---|---|---|---|---|---|---|
| 0 | 0.001 | .02698 | .02183 | .02698 | .02184 | .02681 |
| 0.5 | 0.001 | .02698 | .35573 | .02698 | .33914 | .02733 |
| 0.5 | 1 | .02698 | .02698 | .02698 | .02698 | .02698 |

The cutoff helps when the cosine fits only noise. It also discards a real
cosine if we scale its basis vector down enough. The default 10⁻⁵ preserves
the existing convention. Check column scales and compare held-out errors
before adopting it. The script prints standard deviations too.

## Should each observation count equally?

Run `python -m benchmarks.measure_comparison`. Sample X = U² with U uniform
on [0, 1]. The best constant predictor of X² under this law is 1/5.
Use 128 points, 16 neighbours and a row-normalised Gaussian kernel of
width 0.1. Fit just the constant, without smoothing. Across 100 paired
seeds the uniform fit equals the sample mean in every run.

| Integration weights | Bias | RMSE |
|---|---|---|
| Uniform | −.000323 | .022590 |
| Kernel | −.002137 | .022947 |

The mean absolute difference between fits was .001815. The errors here
are close. Uniform weights answer the question about a typical observation.
Use different masses if the population of interest differs from the sample.

## Does the shift change the answer?

Run `python -m benchmarks.shift_comparison`. On an 80-vertex path with
uniform and degree weights, compare the five smallest eigenvalues with
the direct solve. For shifts 10⁻⁶, 0.01, 1 and 100, the largest absolute
difference was below 10⁻¹² in one run. The largest shift gave the
largest error. Recovering λ from 1/(λ + θ) can lose precision when θ
dwarfs λ. This example checks agreement, and leaves speed and optimal
shift open. Iterative results can vary slightly between runs.

## How long does a local pairing take?

Run `python -m benchmarks.graph_pairing`. It uses 4,000 vertices with eight
steps each. On four threads of an Intel Xeon Gold 6326 these were the medians
of seven runs. Peak traced allocations include the 7.8 MiB result for 16
features and exclude inputs.

| Γ from a walk | Time (ms) | Peak (MiB) |
|---|---:|---:|
| Scalar function, all vertices | 0.8 | 1.6 |
| 16 features, all vertices | 12.4 | 22.9 |
| 16 features, ten vertices | 0.2 | 0.1 |

Summing one outer product per edge took 42.6 ms for 16 features. We now cut
the steps of each vertex into packs of equal size, and multiply two small
matrices per pack.

## Computing a training loss on torch

Run `python -m benchmarks.torch_geometry`. These medians of seven calls
after warmup used 4,096 points in three dimensions, 16 neighbours, 32
float32 trials and one Intel Xeon Gold 6326 CPU thread with PyTorch 2.10.0.
Each pair of training measurements includes backward and a check that
the outputs and gradients agree.

| Calculation | Time (ms) |
|---|---:|
| Pointwise kNN pairings followed by integration | 45.3 |
| Integrate weighted increments directly | 26.9 |
| Irregular edge list | 80.2 |

On a GPU, the neighbour search expands squared norms, which is fast but loses
small distances to rounding in float32. It uses them only to pick candidates,
measures those directly, and falls back to direct differences where rounding
could change the answer.

CUDA runs synchronise before and after each measurement and report
additional peak tensor allocation. See the [training example](../TORCH.md).

## When does KeOps help?

KeOps helps on a GPU with many points, if we want few neighbours. These are times in ms
for float32 normal points, as native / KeOps, with PyTorch 2.10.0 on an NVIDIA A10 that
another job was using. Each is the fastest of several calls after warmup.

| Points | d = 5 | d = 10 | d = 50 | d = 100 |
|---|---:|---:|---:|---:|
| 10,000 | 25 / 19 | 11 / 19 | 14 / 20 | 31 / 22 |
| 20,000 | 58 / 41 | 62 / 38 | 99 / 51 | 106 / 102 |
| 50,000 | 529 / 97 | 552 / 101 | 553 / 142 | 577 / 732 |
| 100,000 | 2,296 / 207 | 2,280 / 235 | 2,325 / 639 | 2,384 / 2,645 |

These have k = 32 neighbours. The native search hardly depends on k, but KeOps does. For
50,000 points in ten dimensions the native search took 528 to 597 ms:

| k | 16 | 32 | 40 | 48 | 64 | 96 |
|---|---:|---:|---:|---:|---:|---:|
| KeOps (ms) | 42 | 58 | 108 | 202 | 372 | 2,161 |

Each query holds d coordinates, k distances and k indices, and KeOps was faster for
50,000 points whenever d + 2k ≤ 128. In each process the first call takes about half a
second longer, which is what KeOps saves in one search of 50,000 points. So
`knn_graph` uses KeOps from there on. Up to four dimensions it uses a tree on the CPU
instead, which took 0.3 s for 100,000 points in three dimensions and needs no compiler.

Run `python -m benchmarks.keops_neighbours` with the keops extra installed to
compare them on your hardware.

## How long does a Hodge spectrum take?

![Time for the spectrum of the Hodge Laplacian](hodge_spectrum.png)

Each curve times one spectrum from the points to all eigenvalues, on 0-, 1- and
2-forms separately. The points sample a torus in R³ uniformly, with 32
neighbours and 50 functions for scalars and forms. The basis holds either
eigenfunctions, which we compute as part of the timing, or polynomials. The
upper row of each pair shows time against the number of points, with stronger
lines for more CPUs. The lower row shows time against the number of CPUs.

- Times are the fastest of several runs, because other work on a shared machine
  only adds time. On CPUs there were five rounds, each running all versions in turn on
  the same CPUs. The A10 GPU had five runs, from an earlier commit of version 0.2.
- CPU runs used an AMD EPYC 9654 node, shared with other jobs. Isolated spikes
  are probably other work on the node.
- A CPU is a hardware thread. The 64 CPUs were 32 physical cores, and ran 32
  threads. With 64 threads on this busy node, torch typically took 10 to 90 times longer.
- The bandwidth is fixed at 0.5, so that every version solves the same problem.
  With 32 neighbours this truncates the kernel for large n. The figure measures
  speed, and its eigenvalues are not estimates for the torus.
- NumPy uses float64 and torch float32.
- The torch CPU times are from an earlier commit of version 0.2. The one timed below takes
  about half as long for 100,000 points.

Run `python -m benchmarks.hodge_spectrum numpy` (or `cpu`, `cuda`) for timings
on your hardware. The measurements are in [hodge_spectrum.csv](hodge_spectrum.csv).

## How does it scale against persistent homology?

![Compute time against persistent homology](homology_scaling.png)

Each time runs from the points to the homology in every degree up to k. Diffusion geometry
(DG) builds one geometry with 32 neighbours and finds the whole spectrum of each Hodge
Laplacian, with torch in float32. Ripser finds the persistence diagrams of the Vietoris–Rips
complex, and GUDHI those of the alpha complex, in all degrees at once. The outputs differ,
so this compares cost and not accuracy. The points sample the same torus as above.

| Time (s) | Points | ripser | alpha | DG, 1 core | DG, 8 cores | DG, 32 cores | DG, A10 GPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| up to H₀ | 10,000 | 16.5 | 1.8 | 1.2 | 0.25 | 0.33 | 0.060 |
| up to H₁ | 2,000 | 18.7 | 0.23 | 0.23 | 0.071 | 0.10 | 0.039 |
| up to H₂ | 1,000 | 29 | 0.095 | 0.16 | 0.062 | 0.094 | 0.046 |
| up to H₂ | 10,000 | – | 1.8 | 1.7 | 0.40 | 0.50 | 0.082 |
| up to H₂ | 100,000 | – | 36 | 30 | 5.7 | 4.3 | 0.86 |
| up to H₂ | 1,000,000 | – | 705 | 770 | 145 | 97 | 19.1 |
| up to H₂ | 10,000,000 | – | – | – | – | – | 336 |

- In R³ the alpha complex is far faster than ripser. From 10,000 to 1,000,000 points it took
  about as long as DG on one core.
- Ripser and GUDHI use one core whatever they are given.
- Times are the fastest of several runs. DG on CPUs had five rounds up to 100,000 points and
  three beyond. Alpha complexes had one run beyond 100,000 points. One GPU had ten runs up to
  1,000,000 points, and several GPUs had five. All had at least three beyond.
- CPU runs used an AMD EPYC 9654 node, and GPU runs three nodes with NVIDIA A10s and eight CPU
  threads. Other jobs shared all of these.

### What if the basis is polynomials?

![Compute time with a polynomial basis](homology_polynomials.png)

Above, the basis is 50 eigenfunctions of the kernel, and finding them takes most of the time.
Here it is 50 orthonormal polynomials in the coordinates instead, so there is no eigenproblem
to solve. The time includes computing the polynomials.

| Time (s) | Points | DG, 1 core | DG, 8 cores | DG, 32 cores | DG, A10 GPU |
|---|---:|---:|---:|---:|---:|
| up to H₀ | 10,000 | 0.31 | 0.085 | 0.16 | 0.020 |
| up to H₁ | 2,000 | 0.15 | 0.052 | 0.069 | 0.020 |
| up to H₂ | 1,000 | 0.12 | 0.057 | 0.079 | 0.031 |
| up to H₂ | 10,000 | 0.93 | 0.23 | 0.34 | 0.042 |
| up to H₂ | 100,000 | 10.7 | 2.6 | 2.4 | 0.34 |
| up to H₂ | 1,000,000 | 243 | 61 | 37 | 6.6 |
| up to H₂ | 10,000,000 | – | – | – | 68 |

Polynomials saved little for a few thousand points and most for many: five times on the GPU for
10,000,000. All the times jump between 100,000 and 200,000 points. There the pointwise fields
start to need more than 1 GiB, so DG computes them again for each operator instead of keeping
them.

### What happens in higher dimensions?

![Compute time against the dimension of the space](homology_dimension.png)

An alpha complex grows quickly with the dimension of the space, because it starts from a
Delaunay triangulation. Here we add noise to the torus in the extra dimensions. These are
seconds for 1,000 points up to H₂:

| Dimension | 3 | 4 | 5 | 6 | 7 | 8 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ripser | 29 | 28 | 31 | 28 | 28 | 27 | 28 |
| alpha | 0.095 | 0.80 | 6.2 | 48 | 380 | – | – |
| DG, 1 core | 0.16 | 0.23 | 0.36 | 0.64 | 1.3 | 2.4 | 7.7 |
| DG, A10 GPU | 0.046 | 0.055 | 0.073 | 0.069 | 0.086 | 0.11 | 0.23 |

Each new dimension multiplied the time for the alpha complex by about eight. In seven
dimensions DG on one core was nearly 300 times faster. In five dimensions, 20,000 points took
465 s for the alpha complex, 6.1 s for DG on one core and 0.20 s on the GPU. DG grows too,
since a 2-form in d dimensions has d(d − 1)/2 components. Soon this is most of the work, and
polynomials took just as long from about six dimensions. Ripser only sees distances. These are
the fastest of at least three runs, except that the longest for the alpha complex (seven
dimensions, and 20,000 points in five) ran once.

### What limits the speed-up on CPUs?

On 32 cores DG was 8.0 times faster than on one for 1,000,000 points, 6.8 times for 100,000
and 3.5 times for 10,000. With polynomials the first was 6.5. A separate profile with
eigenfunctions shows where the time goes, in seconds for 1,000,000 points:

| Stage | 1 core | 8 cores | 32 cores | Speed-up on 32 |
|---|---:|---:|---:|---:|
| Eigensolver: products with the kernel | 544 | 96 | 52 | 10.5 |
| Eigensolver: orthonormalisation | 22.7 | 6.7 | 8.9 | 2.6 |
| Pointwise carré du champ | 130 | 22.9 | 14.9 | 8.7 |
| Integrals for the weak operators | 25.5 | 8.4 | 5.7 | 4.5 |
| Bandwidths and kernel | 15.4 | 2.8 | 3.1 | 4.9 |
| Energy of functions | 12.6 | 4.3 | 4.4 | 2.9 |
| Neighbour search | 11.2 | 2.0 | 1.1 | 9.7 |
| Assembling the sparse matrix | 3.6 | 3.3 | 3.3 | 1.1 |
| Everything else | 5.6 | 3.6 | 4.1 | 1.4 |
| Total | 770 | 150 | 97 | 7.9 |

- **No single stage is to blame.** Products with the kernel scale best, but still take half
  the time on 32 cores. Most other stages gain less.
- **Memory does not keep up.** The products read far more data than fits in the cache, and
  copying memory was only 4.7 times faster on 32 cores than on one. This probably limits
  them most.
- **Some work is serial.** SciPy assembles and renumbers the sparse matrix on one core.
- **Small tasks do not divide well.** Starting the threads for one operation took 7 µs on
  one core and 21 µs on 32. This is why 10,000 points gain nothing beyond 8 cores.
- **Threads can share a core.** On one allocation split between caches, the threads used up
  to twice as much CPU time as each other. Pinning them with
  `OMP_PROC_BIND=close OMP_PLACES=cores` then made a product twice as fast. For whole runs
  with 100,000 points, pinning cut 5.7 s to 4.6 s on 16 cores, changed little on 4 or 8, and
  nearly doubled the time on 32. Try it on your machine before you rely on it.
- Give torch one thread for each physical core, and leave the second hardware thread of the
  core free. When the threads filled every CPU of the job, a run of 1 s sometimes took 30 s.

### Do several GPUs help?

![Compute time on several GPUs](homology_gpus.png)

Yes, if there are millions of points. The package uses one GPU, but
[multi_gpu.py](multi_gpu.py) shows how to share the work. Each GPU takes some rows of the
kernel in the eigensolver, and some blocks of points in the integrals. These are seconds up
to H₂:

| Points | Eigenfunctions, 1 A10 | 2 A10s | 4 A10s | Speed-up on 4 | Polynomials, 1 A10 | 2 A10s | 4 A10s | Speed-up on 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.082 | 0.099 | 0.13 | 0.6 | 0.042 | 0.045 | 0.048 | 0.9 |
| 100,000 | 0.86 | 0.73 | 0.77 | 1.1 | 0.34 | 0.36 | 0.39 | 0.9 |
| 1,000,000 | 19.1 | 13.1 | 10.4 | 1.8 | 6.6 | 5.3 | 4.6 | 1.4 |
| 2,000,000 | 44 | 29 | 19.7 | 2.2 | 13.3 | 10.2 | 7.7 | 1.7 |
| 5,000,000 | 139 | 88 | 57 | 2.4 | 34 | 26 | 19.6 | 1.7 |
| 10,000,000 | 336 | 203 | 129 | 2.6 | 68 | 52 | 40 | 1.7 |

- **The time follows a power law from about 1,000,000 points.** With polynomials it grows
  like n. With eigenfunctions it grew like n^1.25 on one GPU, from there to 10,000,000. The
  products with the kernel grew like n^1.4, and should approach n^1.5 because the solver needs
  about √n of them. The rest grows like n.
- **The products share out almost perfectly.** On one GPU they took about 60% of the time for
  1,000,000 points and 80% for 10,000,000, or 268 s. Halving and quartering these alone
  would give 202 s and 135 s, and we measured 203 s and 129 s. So the speed-up should keep
  growing with n. The node was quiet for these runs on four GPUs. When it was busy they
  took 142 s, and 50 s instead of 40 s with polynomials.
- **Polynomials gain less.** The neighbour search uses the CPU, and takes a third of their
  time on one GPU and more on several.
- **Small problems lose.** The GPUs must wait for each other after each product. Each
  GPU then reads some rows from the others, 2% to 4% of them all for 100,000 points.

### Is float32 accurate enough?

It was for 1,000,000 points, where the eigenfunctions spanned the same space as in float64 to
within a cosine of 0.99999. For 10,000,000 the first 49 still agreed, to 0.999, but the 50th was
a different function (0.35). The symmetry of the torus puts the eigenvalues in pairs, which here
differ by less than 0.2%, and a basis of 50 seems to split the last pair.

We compared the eight lowest eigenvalues from the two bases, with the operators in float32. They
moved by at most 1% on functions and 1-forms, but by up to 20% on 2-forms, which therefore
depend on where the basis stops. Before you interpret these for so many points, repeat the
calculation with a few more or fewer functions.

### Running it

Run `python -m benchmarks.homology_scaling torch` (or `cuda`, `ripser`, `alpha`) with ripser
and gudhi installed. Add `--polynomials` to change the basis, `--dimension 5` for points in five
dimensions, and `--sizes` to choose the numbers of points. The default sizes go up to
10,000,000, which needed 20 GB on an A10. With `cuda` it uses every GPU in
`CUDA_VISIBLE_DEVICES`. Then `python -m benchmarks.plot_homology_scaling`
redraws the figures. The measurements are in [homology_scaling.csv](homology_scaling.csv).

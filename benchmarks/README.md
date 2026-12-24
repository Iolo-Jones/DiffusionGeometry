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
  only adds time. On CPUs there were three rounds, or six with 1 and 4 CPUs. Each
  round ran all versions in turn on the same CPUs. The A10 GPU had five runs.
- CPU runs used an AMD EPYC 9654 node, shared with other jobs. Isolated spikes
  are probably other work on the node.
- A CPU is a hardware thread. The 64 CPUs were 32 physical cores, and ran 32
  threads. With 64 threads on this busy node, torch typically took 10 to 90 times longer.
- The bandwidth is fixed at 0.5, so that every version solves the same problem.
  With 32 neighbours this truncates the kernel for large n. The figure measures
  speed, and its eigenvalues are not estimates for the torus.
- NumPy uses float64 and torch float32.
- The NumPy times with eigenfunctions are from before the basis was checked for missed
  repeated eigenvalues. For 10,000 points the check adds about 0.35 s with eight threads.

Run `python -m benchmarks.hodge_spectrum numpy` (or `cpu`, `cuda`) for timings
on your hardware. The measurements are in [hodge_spectrum.csv](hodge_spectrum.csv).

## How does it scale against ripser?

![Compute time against ripser](ripser_scaling.png)

Each time runs from the points to the homology in every degree up to k. Diffusion geometry
(DG) builds one geometry with 32 neighbours and finds the whole spectrum of each Hodge
Laplacian, with torch in float32. Ripser finds persistence diagrams. The two outputs differ,
so this compares cost and not accuracy. The points sample the same torus as above.

| Time (s) | Points | ripser | DG, 1 core | DG, 8 cores | DG, 32 cores |
|---|---:|---:|---:|---:|---:|
| up to H₀ | 500 | 0.033 | 0.070 | 0.038 | 0.061 |
| up to H₀ | 10,000 | 16.2 | 1.7 | 0.49 | 0.49 |
| up to H₁ | 2,000 | 18.4 | 0.35 | 0.12 | 0.18 |
| up to H₂ | 1,000 | 35.6 | 0.19 | 0.085 | 0.14 |
| up to H₂ | 100,000 | – | 47 | 16 | 8.7 |

- Ripser uses one core whatever it is given. On 32 cores its times changed by less than 2%.
- For 10,000 points DG was 3.5 times faster on eight cores than on one, and more cores did
  not help. The first eight cores here shared one cache. For 100,000 points 32 cores were 5
  to 6 times faster than one.
- Up to H₀, ripser was faster below about 1,000 points.
- Times are the fastest of five rounds on an AMD EPYC 9654 node, shared with other jobs.
  The rounds went through all the core counts in turn.
- Give torch one thread for each physical core, and leave the second hardware thread of the
  core free. When the threads filled every CPU of the job, a run of 1 s sometimes took 30 s.

Run `python -m benchmarks.ripser_scaling torch` (or `ripser`) with ripser installed, and
`python -m benchmarks.plot_ripser_scaling` to redraw the figure. The measurements are in
[ripser_scaling.csv](ripser_scaling.csv).

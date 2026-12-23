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

For duplicate columns and near dependence, run
`python -m benchmarks.gram_ablation --save inputs.npz`. This separate
35-fit experiment uses a single sample and scales each threshold by
the largest Gram eigenvalue.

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
difference was below 5 × 10⁻¹³ in one run. The largest shift gave the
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

Neighbour search took 9, 11 and 8 ms for blocks of 256, 1,024 and
4,096 queries. Expanding squared norms is fast but loses small distances
to rounding in float32. The search uses it only to pick candidates, measures
those directly, and falls back to direct differences where rounding could
change the answer.

CUDA runs synchronise before and after each measurement and report
additional peak tensor allocation. See the [training example](../TORCH.md).

## When does KeOps help?

KeOps helps on a GPU with tens of thousands of points or more in over four
dimensions. Elsewhere the native search is as fast or faster. These are the
fastest of three calls after warmup, for 32 neighbours of normal float32 points,
with PyTorch 2.10.0 on a shared NVIDIA A10 and on four threads of an Intel Xeon
Gold 6326. The distances agreed to 2 × 10⁻⁶.

| Device | Dimension | Points | Native | KeOps |
|---|---:|---:|---:|---:|
| CPU | 3 | 10,000 | 22 ms | 66 ms |
| CPU | 50 | 10,000 | 124 ms | 914 ms |
| GPU | 3 | 100,000 | 142 ms | 263 ms |
| GPU | 10 | 10,000 | 26 ms | 20 ms |
| GPU | 10 | 100,000 | 2,262 ms | 287 ms |
| GPU | 50 | 50,000 | 556 ms | 206 ms |

The first call with a fresh cache compiles for several seconds. Run
`python -m benchmarks.keops_neighbours` with the keops extra installed to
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

Run `python -m benchmarks.hodge_spectrum numpy` (or `cpu`, `cuda`) for timings
on your hardware. The measurements are in [hodge_spectrum.csv](hodge_spectrum.csv).

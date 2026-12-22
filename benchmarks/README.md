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

## How much memory does a local pairing need?

Run `python -m benchmarks.graph_pairing`. On an AMD EPYC 9V74 with NumPy
2.3.5, 4,000 vertices, eight steps per vertex and 16 float64 features,
the edge list gave these medians over seven runs. Peak traced allocations
were measured separately and exclude inputs.

| Outer product budget | Time (ms) | Peak (MiB) |
|---|---:|---:|
| 256 KiB | 31.4 | 9.9 |
| 1 MiB | 27.5 | 10.8 |
| 4 MiB | 33.7 | 15.0 |
| 16 MiB | 44.3 | 31.5 |
| One pass | 53.4 | 95.4 |

One product per edge costs 32,000 × 16² × 8 bytes before summation.
The 1 MiB default bounds this temporary while keeping loop overhead low
here. Cache size, memory bandwidth and feature count affect the trade-off.
Set `block_bytes=None` to try one pass. Scalar inputs already fit in
one block at every setting above.

On the existing walk, replacing the per-row loop with grouped sums took
all rows from 42 to 30 ms for 16 features and 34 to 0.45 ms for scalars.
For ten rows with 16 features, setup cost increased time from 0.11 to
0.18 ms. These timings describe one machine.

## Computing a training loss on torch

Run `python -m benchmarks.torch_geometry`. These medians of seven calls
after warmup used 4,096 points in three dimensions, 16 neighbours, 32
float32 trials and one Intel Xeon Gold 6326 CPU thread with PyTorch 2.10.0.
Each pair of training measurements includes backward and a check that
the outputs and gradients agree.

| Calculation | Time (ms) |
|---|---:|
| Pointwise kNN pairings followed by integration | 58.8 |
| Integrate weighted increments directly | 39.3 |
| Irregular edge list, all outer products | 811.4 |
| Irregular edge list, grouped matrix products | 90.1 |

Neighbour search took 101, 103 and 115 ms for blocks of 256, 1,024 and
4,096 queries. Expanding squared norms is fast but loses small distances
to rounding in float32. The search uses it only to pick candidates, measures
those directly, and falls back to direct differences where rounding could
change the answer.

CUDA runs synchronise before and after each measurement and report
additional peak tensor allocation. See the [training example](../TORCH.md).

## When does KeOps help?

Run `python -m benchmarks.keops_neighbours` with the keops extra installed.
For float32 points in three dimensions with 16 neighbours, the first
KeOps call with a fresh compilation cache took 6.72 s on an AMD EPYC 9V74.
The table shows medians of seven subsequent calls with PyTorch 2.10.0 and
PyKeOps 2.3, on one Intel Xeon Gold 6326 thread and on a shared NVIDIA A10.

| Device | Points | Native torch | KeOps |
|---|---:|---:|---:|
| CPU | 4,096 | 108 ms | 52 ms |
| CPU | 8,192 | 362 ms | 178 ms |
| GPU | 8,192 | 17 ms | 9 ms |
| GPU | 32,768 | 242 ms | 24 ms |
| GPU | 100,000 | 2,256 ms | 91 ms |

The benchmark checks distance agreement. On CUDA the allocation counter
tracks memory managed by torch, which may exclude KeOps allocations.

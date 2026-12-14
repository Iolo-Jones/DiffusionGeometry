# Changes for 0.2.0 (unreleased)

## Fitting a function from samples

When two basis functions nearly agree, a small change in the readings can
produce a large change in their fitted coefficients. The default fit still
discards Gram eigenvalues at or below 10⁻⁵. To shrink coefficients gradually,
use `Function.from_pointwise_basis(values, geometry, method="tikhonov", alpha=0.01)`.
Choose the penalty on held-out data. A fit using only the first few basis
functions now solves the smaller least-squares problem directly.

The [fit comparison](benchmarks/README.md) shows when the cutoff helps and
when it removes a useful signal. Check the scale of the basis before tuning.

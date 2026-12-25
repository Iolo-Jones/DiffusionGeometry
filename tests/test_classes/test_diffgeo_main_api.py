import numpy as np

from diffusion_geometry.tensors import VectorFieldSpace
from diffusion_geometry import Function, LinearOperator
from diffusion_geometry.core import DiffusionGeometry


def test_projection_round_trip(setup_geom):
    dg = setup_geom
    f = np.random.RandomState(0).randn(dg.n)
    func = Function.from_pointwise_basis(f, dg)
    f_rec = func.to_pointwise_basis()
    r = f - f_rec
    # Residual should be orthogonal to span{u} in the measure-weighted inner product
    ortho = (dg.measure[:, None] * dg.function_basis).T @ r
    rel = np.linalg.norm(ortho) / (np.linalg.norm(f) + 1e-12)
    assert rel < 1e-6


def test_linear_operator_works_with_compatible_spaces(setup_geom):
    dg = setup_geom
    canonical_space = dg.vector_field_space
    noncanonical_space = VectorFieldSpace(dg)

    weak_canonical = np.zeros_like(canonical_space.gram)
    weak_noncanonical = np.zeros_like(noncanonical_space.gram)

    canon_op = LinearOperator(
        domain=canonical_space,
        codomain=canonical_space,
        weak_matrix=weak_canonical,
    )

    rogue_op = LinearOperator(
        domain=noncanonical_space,
        codomain=noncanonical_space,
        weak_matrix=weak_noncanonical,
    )

    vector = canonical_space.wrap(np.zeros(canonical_space.dim))

    # Should not raise
    rogue_op(vector)

    # Should not raise
    _ = canon_op @ rogue_op


def test_from_point_cloud_bandlimit_resolves_basis_and_measure():
    rng = np.random.default_rng(0)
    data = rng.standard_normal((80, 3))

    dg = DiffusionGeometry.from_point_cloud(
        data_matrix=data,
        regularisation_method="bandlimit",
        knn_kernel=16,
        knn_bandwidth=8,
        n_function_basis=12,
    )

    assert dg.n == data.shape[0]
    assert dg.immersion_coords.shape == data.shape
    assert np.isfinite(dg.immersion_coords).all()

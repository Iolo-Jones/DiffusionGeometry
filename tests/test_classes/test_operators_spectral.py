import pytest
import numpy as np
from diffusion_geometry.operators import LinearOperator, identity, zero


def test_spectral_decomposition_properties(setup_geom):
    dg = setup_geom
    space = dg.function_space
    dim = space.dim

    # 1. Self-adjoint case
    # Construct a random symmetric matrix for the weak form
    rng = np.random.default_rng(42)
    A = rng.standard_normal((dim, dim))
    weak_sym = A + A.T
    op_sym = LinearOperator(domain=space, codomain=space, weak_matrix=weak_sym)

    assert op_sym.is_self_adjoint

    vals, coords = op_sym._spectral_decomposition()
    # Check shape: (K,) and (K, K) where K is basis size
    K = space.orthonormal_basis.shape[1]
    assert vals.shape == (K,)
    assert coords.shape == (K, K)

    # Check eigenvalue sorting (ascending for real)
    assert np.all(np.diff(vals) >= 0)

    # Check spectral decomposition property: A_coords = V D V.T
    # The A in coords is basis.T @ weak @ basis
    basis = space.orthonormal_basis
    A_coords = basis.conj().T @ weak_sym @ basis
    assert np.allclose(coords @ np.diag(vals) @ coords.conj().T, A_coords)


def test_inverse_full_rank(setup_geom):
    dg = setup_geom
    space = dg.function_space

    # Use identity + small noise to ensure full rank but distinct eigvals
    op = identity(space)
    rng = np.random.default_rng(43)
    noise = rng.standard_normal(op.matrix.shape) * 0.01
    op_noisy = LinearOperator(
        domain=space, codomain=space, strong_matrix=op.matrix + noise
    )

    op_inv = op_noisy.inverse()

    # L * L^-1 should be identity (if full rank)
    res = op_noisy @ op_inv
    expected = identity(space)

    # Note: since the operator might be restricted by the basis,
    # we check consistency on the subspace.
    # The simplest check is (L @ L^-1).matrix vs restricted identity
    basis = space.orthonormal_basis
    gram = space.gram
    proj_identity = basis @ basis.conj().T @ gram

    assert np.allclose(res.matrix, proj_identity, atol=1e-10)


def test_inverse_low_rank_pseudo(setup_geom):
    dg = setup_geom
    space = dg.function_space
    basis = space.orthonormal_basis
    K = basis.shape[1]

    if K < 2:
        pytest.skip("Space too small for low-rank test")

    # Create rank-1 operator in the orthonormal basis
    # A = v v* where v is the first basis vector
    v_coords = np.zeros((K, 1))
    v_coords[0] = 1.0
    A_coords = v_coords @ v_coords.T

    # Lift to full space strong matrix: Φ A Φ* G
    strong = basis @ A_coords @ basis.conj().T @ space.gram
    op_low_rank = LinearOperator(domain=space, codomain=space, strong_matrix=strong)

    op_inv = op_low_rank.inverse(rcond=0.5)

    # Moore-Penrose property: L @ L_inv @ L = L
    res = op_low_rank @ op_inv @ op_low_rank
    assert np.allclose(res.matrix, op_low_rank.matrix)

    # Check that only one eigenvalue is kept
    vals = op_low_rank.spectrum(eigvals_only=True)
    assert np.count_nonzero(np.abs(vals) > 0.5) == 1


def test_inverse_rcond_masking(setup_geom):
    dg = setup_geom
    space = dg.function_space
    basis = space.orthonormal_basis
    K = basis.shape[1]

    # Create operator with specific eigenvalues: 1.0, 0.1, 0.01
    if K < 3:
        pytest.skip("Space too small for rcond test")

    vals_diag = np.zeros(K)
    vals_diag[0] = 1.0
    vals_diag[1] = 0.1
    vals_diag[2] = 0.01

    strong = basis @ np.diag(vals_diag) @ basis.conj().T @ space.gram
    op = LinearOperator(domain=space, codomain=space, strong_matrix=strong)

    # rcond = 0.05 should keep 1.0 and 0.1, but mask 0.01
    op_inv = op.inverse(rcond=0.05)
    vals_out = op_inv.spectrum(eigvals_only=True)

    # The eigenvalues of the inverse should be 1/1.0, 1/0.1, and 0
    kept_vals = vals_out[np.abs(vals_out) > 1e-10]
    expected_vals = [1.0 / 1.0, 1.0 / 0.1]

    # Check that our specific inverted values exist in the result
    for val in expected_vals:
        assert np.any(np.isclose(kept_vals, val))

    # Verify that 1/0.01 is NOT present
    assert not np.any(np.isclose(kept_vals, 1.0 / 0.01))

    # Verify we didn't keep too many
    # If the operator was zero everywhere else, we should have exactly 2
    assert np.count_nonzero(np.abs(vals_out) > 1e-10) == 2


def test_spectral_edge_cases(setup_geom):
    dg = setup_geom
    space = dg.function_space

    # Zero operator
    op_zero = zero(space)
    vals, vecs = op_zero.spectrum()
    assert np.allclose(vals, 0)

    op_inv = op_zero.inverse()
    assert np.allclose(op_inv.matrix, 0)

    # Test with empty space if possible (not typical, but spectrum() handles it)
    # We can't easily create an empty space via setup_geom without mocking,
    # but we can check the logic on a zero-dim array if the class allowed it.
    # For now, zero operator is a good surrogate for "no signal".


def _weak_on_points(mass, energy, trials=None):
    """A weak energy with prescribed integration weights and optional trials."""
    from diffusion_geometry.core import DiffusionGeometry

    i = np.arange(len(mass))
    dg = DiffusionGeometry.from_graph_kernel(
        np.stack([i, i]), np.ones(i.size), i[:, None],
        measure=np.asarray(mass), function_basis=trials,
    )
    return LinearOperator(dg.function_space, dg.function_space, weak_matrix=energy)


@pytest.mark.parametrize("shift", [1e-3, 0.1, 10.0])
def test_shift_preserves_harmonic_mode_and_repeated_cluster(shift):
    op = _weak_on_points([2, 3, 4], np.diag([0, 6, 8]))
    values, modes, info = op.spectrum(method="shift_invert", shift=shift, return_info=True)
    np.testing.assert_allclose(values, [0, 2, 2], atol=1e-12)
    gram = op.domain.gram
    v = modes.coeffs.T
    np.testing.assert_allclose(v.T @ gram @ v, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(v[:, 1:] @ v[:, 1:].T @ gram, np.diag([0, 1, 1]), atol=1e-12)
    assert info["retained_rank"] == 3
    assert max(info["full_residual"]) < 1e-12
    assert max(info["projected_residual"]) < 1e-12
    inverse = op.shifted_resolvent(shift=shift)
    np.testing.assert_allclose(inverse(modes).coeffs, modes.coeffs / (values[:, None] + shift))


@pytest.mark.parametrize("shift", [1e-3, 0.1, 10.0])
def test_shift_invert_iterative_congruence(shift):
    rng = np.random.default_rng(42)
    trials = np.eye(28) + 0.05 * rng.normal(size=(28, 28))
    mass = np.linspace(1.0, 3.0, 28)
    expected = np.arange(28, dtype=float)
    expected[2] = 1
    energy = trials.T @ np.diag(mass * expected) @ trials
    op = _weak_on_points(mass, energy, trials)
    values, modes, info = op.spectrum(method="shift_invert", shift=shift, k=4, return_info=True)
    assert info["solver"] == "shift_invert"
    np.testing.assert_allclose(values, expected[:4], atol=1e-10)
    np.testing.assert_allclose(values, op.spectrum(eigvals_only=True)[:4], atol=1e-10)
    v = modes.coeffs.T
    np.testing.assert_allclose(v.T @ op.domain.gram @ v, np.eye(4), atol=1e-10)
    assert max(info["full_residual"]) < 1e-9
    clustered = trials @ v[:, 1:3]
    target = np.diag([0, 1, 1] + [0] * 25)
    np.testing.assert_allclose(clustered @ clustered.T * mass, target, atol=1e-10)


def test_shifted_action_is_a_mass_weighted_solve():
    op = _weak_on_points([2, 3], np.array([[1.0, -1.0], [-1.0, 1.0]]))
    action = op.shifted_resolvent(shift=0.25)
    x = op.domain.wrap(np.arange(12.0).reshape(2, 3, 2))
    y = action(x)
    np.testing.assert_allclose(
        y.coeffs @ (op.weak + 0.25 * op.domain.gram), x.coeffs @ op.domain.gram, atol=1e-12
    )
    np.testing.assert_allclose(action.spectrum(k=1, eigvals_only=True), [0], atol=1e-12)


def test_duplicated_trials_and_incompatible_kernel():
    trials = np.array([[1.0, 1.0], [1.0, 1.0]])
    op = _weak_on_points([1, 1], trials.T @ trials, trials)
    values, info = op.spectrum(method="shift_invert", shift=1, eigvals_only=True, return_info=True)
    np.testing.assert_allclose(values, [1])
    assert info["rank"] == info["retained_rank"] == 1
    bad = LinearOperator(op.domain, op.domain, weak_matrix=np.eye(2))
    with pytest.raises(ValueError, match="representative"):
        bad.shifted_resolvent(shift=1)
    assert bad.spectrum(method="direct", eigvals_only=True).shape == (1,)


def test_cutoff_is_distinct_from_machine_null():
    op = _weak_on_points([1, 1e-7], np.array([[2, 1], [1, 2]]))
    values, info = op.spectrum(method="shift_invert", shift=1, eigvals_only=True, return_info=True)
    assert info["rank"] == 2 and info["retained_rank"] == 1
    np.testing.assert_allclose(values, [2])
    np.testing.assert_allclose(info["projected_residual"], [0])
    np.testing.assert_allclose(info["full_residual"], [1])


def test_sparse_disconnected_graph(monkeypatch):
    from scipy import sparse

    edges = sparse.diags([1, -1], [0, 1], shape=(19, 20), dtype=float)
    block = edges.T @ edges
    energy = sparse.block_diag([block, block], format="csc")
    op = _weak_on_points(np.ones(40), energy)

    def fail(*args, **kwargs):
        pytest.fail("Sparse solve converted its reduced energy to dense.")

    monkeypatch.setattr(sparse.csc_matrix, "toarray", fail)
    action = op.shifted_resolvent(shift=0.1)
    values, info = action.spectrum(k=4, eigvals_only=True, return_info=True)
    gap = 2 - 2 * np.cos(np.pi / 20)
    np.testing.assert_allclose(values, [0, 0, gap, gap], atol=1e-10)
    assert max(info["projected_residual"]) < 1e-10


def test_shifted_form_laplacian(setup_geom):
    op = setup_geom.laplacian(1)
    values = op.spectrum(method="shift_invert", shift=0.2, k=1, eigvals_only=True)
    np.testing.assert_allclose(values, op.spectrum(eigvals_only=True)[:1], atol=1e-9)


def test_shifted_validation():
    op = _weak_on_points([1, 1], np.eye(2))
    for shift in [None, -1, 0, np.inf, np.nan]:
        with pytest.raises(ValueError, match="shift"):
            op.spectrum(method="shift_invert", shift=shift)
    for k in [0, -1, True, 1.5, 3]:
        with pytest.raises(ValueError, match="rank"):
            op.spectrum(method="shift_invert", k=k, shift=1)
    for matrix in [np.array([[1, 1], [0, 1]]), np.diag([-0.1, 1])]:
        bad = _weak_on_points([1, 1], matrix)
        with pytest.raises(ValueError):
            bad.shifted_resolvent(shift=1)
    empty = _weak_on_points([1e-8, 1e-8], np.eye(2))
    values, modes = empty.spectrum(method="shift_invert", shift=1)
    assert values.size == 0 and modes.coeffs.shape == (0, 2)


def test_shifted_factorisation_error(monkeypatch):
    from scipy import linalg

    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(linalg, "cho_factor", fail)
    with pytest.raises(np.linalg.LinAlgError, match="Shifted factorisation"):
        _weak_on_points([1, 1], np.eye(2)).shifted_resolvent(shift=1)


def test_solver_nonconvergence_does_not_return_partial_modes(monkeypatch):
    from scipy.sparse import linalg

    def fail(*args, **kwargs):
        raise linalg.ArpackNoConvergence("incomplete", np.array([]), np.empty((20, 0)))

    monkeypatch.setattr(linalg, "eigsh", fail)
    op = _weak_on_points(np.ones(20), np.eye(20))
    with pytest.raises(RuntimeError, match="failed to converge"):
        op.spectrum(method="shift_invert", shift=0.1, k=2)


def test_harmonic_projection_uses_mass_and_preserves_batches():
    op = _weak_on_points([1, 3], np.array([[1, -1], [-1, 1]]))
    project = op.harmonic_projection(tol=1e-10)
    assert isinstance(project, LinearOperator)
    np.testing.assert_allclose(project.matrix, [[0.25, 0.75], [0.25, 0.75]])
    np.testing.assert_allclose(project.matrix @ project.matrix, project.matrix)
    np.testing.assert_allclose(project.weak, project.weak.T)
    batch = op.domain.wrap(np.arange(12.0).reshape(2, 3, 2))
    expected = np.average(batch.coeffs, axis=-1, weights=[1, 3])
    np.testing.assert_allclose(project(batch).coeffs, np.stack([expected, expected], axis=-1))


def test_heat_flow_semigroup_and_equilibrium():
    op = _weak_on_points([1, 3], np.array([[1, -1], [-1, 1]]))
    project = op.harmonic_projection(tol=1e-10)
    np.testing.assert_allclose(op.heat_flow(0).matrix, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(
        (op.heat_flow(0.25) @ op.heat_flow(0.5)).matrix, op.heat_flow(0.75).matrix
    )
    np.testing.assert_allclose(op.heat_flow(100).matrix, project.matrix)
    # [3, -1] has zero weighted mean and eigenvalue 4/3.
    x = op.domain.wrap(np.array([3.0, -1.0]))
    np.testing.assert_allclose(op.heat_flow(0.75)(x).coeffs, x.coeffs / np.e)


def test_harmonic_threshold_does_not_change_heat_or_gram_cutoff():
    op = _weak_on_points([1, 1, 1e-8], np.diag([0, 0.5, 0]))
    np.testing.assert_allclose(op.harmonic_projection(tol=0.25).matrix, np.diag([1, 0, 0]))
    np.testing.assert_allclose(op.harmonic_projection(tol=0.5).matrix, np.diag([1, 1, 0]))
    np.testing.assert_allclose(op.heat_flow(2).matrix, np.diag([1, 1 / np.e, 0]))
    with pytest.raises(TypeError):
        op.harmonic_projection()


@pytest.mark.parametrize("value", [-1, np.inf, np.nan, True, 1j])
def test_spectral_action_parameters(value):
    op = _weak_on_points([1, 1], np.eye(2))
    with pytest.raises(ValueError):
        op.heat_flow(value)
    with pytest.raises(ValueError):
        op.harmonic_projection(tol=value)


def test_spectral_action_checks_and_reuses_full_spectrum(monkeypatch):
    from scipy import linalg

    def unexpected(*args, **kwargs):
        pytest.fail("unnecessary factorisation")

    op = _weak_on_points([1, 1], np.eye(2))
    monkeypatch.setattr(linalg, "cho_factor", unexpected)
    op.heat_flow(1)
    monkeypatch.setattr(linalg, "eigh", unexpected)
    op.heat_flow(2)
    op.harmonic_projection(tol=0.5)


def test_spectral_actions_require_well_defined_nonnegative_energy():
    op = _weak_on_points([1, 1], np.eye(2))
    other = _weak_on_points([1, 1], np.eye(2))
    invalid = [
        LinearOperator(op.domain, other.domain, weak_matrix=np.eye(2)),
        _weak_on_points([1, 1], np.diag([-1, 1])),
        _weak_on_points([1, 1], np.eye(2), trials=np.ones((2, 2))),
        _weak_on_points([1, 1], np.array([[0, 1], [0, 0]])),
    ]
    for energy in invalid:
        with pytest.raises(ValueError):
            energy.heat_flow(1)
        with pytest.raises(ValueError):
            energy.harmonic_projection(tol=0.1)

import pytest
import numpy as np
from scipy import sparse

from diffusion_geometry.core import knn_graph, markov_chain
from diffusion_geometry import DiffusionGeometry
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

    vals, coords = op_sym._eigensystem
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
    inverse = op.shifted_resolvent(shift=shift)
    values, modes = inverse.spectrum(3)
    np.testing.assert_allclose(values, [0, 2, 2], atol=1e-12)
    gram = op.domain.gram
    v = modes.coeffs.T
    np.testing.assert_allclose(v.T @ gram @ v, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(v[:, 1:] @ v[:, 1:].T @ gram, np.diag([0, 1, 1]), atol=1e-12)
    np.testing.assert_allclose(op.weak @ v, gram @ v * values, atol=1e-12)
    np.testing.assert_allclose(inverse(modes).coeffs, modes.coeffs / (values[:, None] + shift))


@pytest.mark.parametrize("shift", [1e-3, 0.1, 10.0])
def test_lowest_modes_by_shift_invert(shift):
    rng = np.random.default_rng(42)
    trials = np.eye(28) + 0.05 * rng.normal(size=(28, 28))
    mass = np.linspace(1.0, 3.0, 28)
    expected = np.arange(28, dtype=float)
    expected[2] = 1
    energy = trials.T @ np.diag(mass * expected) @ trials
    op = _weak_on_points(mass, energy, trials)
    values, modes = op.shifted_resolvent(shift=shift).spectrum(4)
    np.testing.assert_allclose(values, expected[:4], atol=1e-10)
    np.testing.assert_allclose(values, op.spectrum(eigvals_only=True)[:4], atol=1e-10)
    v = modes.coeffs.T
    np.testing.assert_allclose(v.T @ op.domain.gram @ v, np.eye(4), atol=1e-10)
    np.testing.assert_allclose(op.weak @ v, op.domain.gram @ v * values, atol=1e-9)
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
    np.testing.assert_allclose(action.spectrum(1, eigvals_only=True), [0], atol=1e-12)


def test_directions_below_the_gram_cutoff_are_left_out():
    trials = np.array([[1.0, 1.0], [1.0, 1.0]])
    repeated = _weak_on_points([1, 1], trials.T @ trials, trials)
    np.testing.assert_allclose(repeated.spectrum(eigvals_only=True), [1])
    light = _weak_on_points([1, 1e-7], np.array([[2, 1], [1, 2]]))
    np.testing.assert_allclose(light.shifted_resolvent(shift=1).spectrum(1)[0], [2])
    with pytest.raises(ValueError, match="retained"):
        light.shifted_resolvent(shift=1).spectrum(2)


def test_sparse_operators_stay_sparse(monkeypatch):
    from scipy import sparse

    edges = sparse.diags([1, -1], [0, 1], shape=(19, 20), dtype=float)
    block = edges.T @ edges
    energy = sparse.block_diag([block, block], format="csc")
    mass = np.linspace(1, 2, 40)
    op, dense = _weak_on_points(mass, energy), _weak_on_points(mass, energy.toarray())

    monkeypatch.setattr(sparse.csc_matrix, "toarray", lambda *_: pytest.fail("made dense"))
    resolvent = op.shifted_resolvent(shift=0.1)
    values, modes = resolvent.spectrum(4)
    np.testing.assert_allclose(values, dense.spectrum(eigvals_only=True)[:4], atol=1e-10)
    np.testing.assert_allclose(modes.coeffs * mass @ modes.coeffs.T, np.eye(4), atol=1e-10)
    f = np.arange(80.0).reshape(2, 40)
    expected = dense.shifted_resolvent(shift=0.1)(dense.domain.wrap(f)).coeffs
    np.testing.assert_allclose(resolvent(op.domain.wrap(f)).coeffs, expected)
    with pytest.raises(np.linalg.LinAlgError):
        (-1 * op).shifted_resolvent(shift=0.1)


@pytest.mark.parametrize("phase", [0, 0.3j])
@pytest.mark.parametrize("k", [1, 5, 6])
def test_sparse_operators_with_complex_fields_and_all_modes(phase, k):
    from scipy import sparse

    # A path with a phase on each edge is Hermitian.
    step = sparse.diags([np.full(5, -1 + phase)], [1], shape=(6, 6))
    energy = (2 * sparse.eye(6) + step + step.conj().T).tocsc()
    mass = np.linspace(1, 2, 6)
    op, dense = _weak_on_points(mass, energy), _weak_on_points(mass, energy.toarray())
    resolvent = op.shifted_resolvent(shift=0.1)

    values, modes = resolvent.spectrum(k)
    np.testing.assert_allclose(values, dense.spectrum(eigvals_only=True)[:k], atol=1e-10)
    c = modes.coeffs
    np.testing.assert_allclose(c.conj() * mass @ c.T, np.eye(k), atol=1e-10)
    f = np.arange(6) + 1j * np.arange(6)[::-1]
    u = resolvent(op.domain.wrap(f)).coeffs
    np.testing.assert_allclose(energy @ u + 0.1 * mass * u, mass * f, atol=1e-10)


def test_shifted_form_laplacian(setup_geom):
    op = setup_geom.laplacian(1)
    values = op.shifted_resolvent(shift=0.2).spectrum(1, eigvals_only=True)
    np.testing.assert_allclose(values, op.spectrum(eigvals_only=True)[:1], atol=1e-9)


def test_shifted_validation():
    op = _weak_on_points([1, 1], np.eye(2))
    for shift in [None, -1, 0, np.inf, np.nan]:
        with pytest.raises(ValueError, match="shift"):
            op.shifted_resolvent(shift=shift)
    for k in [0, -1, 3]:
        with pytest.raises(ValueError, match="k must be"):
            op.shifted_resolvent(shift=1).spectrum(k)
    skew = _weak_on_points([1, 1], np.array([[1, 1], [0, 1]]))
    for solve in (
        lambda: skew.shifted_resolvent(shift=1),
        lambda: skew.heat_flow(1),
        lambda: skew.harmonic_projection(tol=1),
    ):
        with pytest.raises(ValueError, match="self-adjoint"):
            solve()


def test_shift_must_exceed_the_most_negative_eigenvalue():
    op = _weak_on_points([1, 1], np.diag([-0.5, 1]))
    np.testing.assert_allclose(op.shifted_resolvent(shift=1).spectrum(2)[0], [-0.5, 1])
    with pytest.raises(np.linalg.LinAlgError):
        op.shifted_resolvent(shift=0.4)


def test_inverse_of_a_real_operator_is_real():
    # Rotation by 90° has eigenvalues ±i.
    turn = np.array([[0.0, -1.0], [1.0, 0.0]])
    op = _weak_on_points([1, 1], turn)
    assert op.inverse().matrix.dtype == float
    np.testing.assert_allclose(op.inverse().matrix, turn.T, atol=1e-14)


def test_scalars_multiply_operators_from_either_side():
    op = _weak_on_points([1, 2], np.eye(2))
    for product in (np.float64(2) * op, op * np.float64(2), 2 * op):
        assert isinstance(product, LinearOperator)
        np.testing.assert_allclose(product.weak, 2 * np.eye(2))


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


@pytest.mark.parametrize("value", [-1, np.inf, np.nan])
def test_spectral_action_parameters(value):
    op = _weak_on_points([1, 1], np.eye(2))
    with pytest.raises(ValueError):
        op.heat_flow(value)
    with pytest.raises(ValueError):
        op.harmonic_projection(tol=value)


def test_spectral_actions_share_one_decomposition(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("unnecessary factorisation")

    op = _weak_on_points([1, 1], np.eye(2))
    op.heat_flow(1)
    monkeypatch.setattr(np.linalg, "eigh", unexpected)
    op.heat_flow(2)
    op.harmonic_projection(tol=0.5)


def test_spectral_actions_require_self_adjoint_endomorphisms():
    op = _weak_on_points([1, 1], np.eye(2))
    other = _weak_on_points([1, 1], np.eye(2))
    invalid = [
        LinearOperator(op.domain, other.domain, weak_matrix=np.eye(2)),
        _weak_on_points([1, 1], np.array([[0, 1], [0, 0]])),
    ]
    for energy in invalid:
        with pytest.raises(ValueError):
            energy.heat_flow(1)
        with pytest.raises(ValueError):
            energy.harmonic_projection(tol=0.1)


def test_repeated_real_eigenvalues_are_sorted():
    # Rounding gives some repeated eigenvalues a small imaginary part.
    i = np.arange(8)
    edges = np.stack((np.r_[i, (i + 1) % 8], np.r_[(i + 1) % 8, i]))
    space = DiffusionGeometry.from_edges(edges).function_space
    values = np.array([-3.0, -3, -3, 1, 2, 2, 4, 5])
    for seed in range(10):
        change = np.random.default_rng(seed).normal(size=(8, 8))
        matrix = change @ np.diag(values) @ np.linalg.inv(change)
        found = LinearOperator(space, space, strong_matrix=matrix).spectrum(eigvals_only=True)
        np.testing.assert_allclose(found, values, atol=1e-3)


def test_conjugate_eigenvalues_have_a_fixed_order():
    i = np.arange(40)
    edges = np.stack((np.r_[i, (i + 1) % 40], np.r_[(i + 1) % 40, i]))
    space = DiffusionGeometry.from_edges(edges).function_space
    # Twenty plane rotations with speeds c have eigenvalues -ic and ic.
    speeds = np.arange(1.0, 21)
    rotations = np.kron(np.diag(speeds), [[0, 1], [-1, 0]])
    found = LinearOperator(space, space, strong_matrix=rotations).spectrum(eigvals_only=True)
    np.testing.assert_allclose(found, 1j * np.stack((-speeds, speeds), axis=1).ravel(), atol=1e-9)


def test_apply_and_compose_sparse_weak_matrices(setup_geom):
    dense = setup_geom.laplacian(0)
    space = dense.domain
    op = LinearOperator(space, space, weak_matrix=sparse.csc_matrix(dense.weak))
    f = space.wrap(np.arange(1.0, space.dim + 1))
    np.testing.assert_allclose(op(f).coeffs, dense(f).coeffs)
    np.testing.assert_allclose((op @ dense).weak, (dense @ dense).weak)
    np.testing.assert_allclose((dense @ op).weak, (dense @ dense).weak)


def test_laplacian_of_single_precision_fields_is_self_adjoint():
    for seed in range(12):
        x = np.random.default_rng(seed).normal(size=(400, 3)).astype(np.float32)
        distances, neighbours = knn_graph(x, 16)
        kernel, _ = markov_chain(distances, neighbours)
        dg = DiffusionGeometry.from_knn_kernel(
            neighbours, kernel.astype(np.float32), x,
            function_basis=np.c_[np.ones(400), x, x**2].astype(np.float32),
        )
        assert dg.laplacian(1).is_self_adjoint and dg.laplacian(2).is_self_adjoint

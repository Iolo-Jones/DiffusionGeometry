"""Numerical agreement, differentiability and lifetime of device tensors."""

import gc
import weakref

import numpy as np
import pytest

from diffusion_geometry import DiffusionGeometry as DG
from diffusion_geometry import Function, IndexMap

torch = pytest.importorskip("torch")


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param, 0) if request.param == "cuda" else torch.device("cpu")


@pytest.mark.parametrize("width", [0.9, None])
@pytest.mark.parametrize("smoothing", ["none", "diffusion", "bandlimit"])
def test_point_cloud_matches_numpy(device, width, smoothing):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(24, 3))
    u = rng.normal(size=(24, 4))
    options = dict(
        knn_kernel=9,
        fixed_bandwidth=width,
        n_coefficients=2,
        regularisation_method=smoothing,
        measure="kernel",
    )
    ref = DG.from_point_cloud(x, function_basis=u, **options)
    points = torch.tensor(x, device=device, requires_grad=True)
    dg = DG.from_point_cloud(
        points, function_basis=torch.tensor(u, device=device), **options
    )

    def quantities(g):
        f = g.function(g.immersion_coords.T)
        yield g.measure
        yield g.immersion_coords
        yield g.laplacian(0).weak
        yield g.laplacian(0).spectrum(eigvals_only=True)
        yield g.grad(f).coeffs
        yield g.d(1).weak
        yield g.hessian.weak
        yield g.levi_civita.weak
        yield g.sectional_curvature(g.grad(f[0]), g.grad(f[1]))
        yield g.form_space(2).gram
        yield g.tensor02sym_space.gram
        yield g.laplacian(1).weak
        yield g.inner(f, f)
        yield g.laplacian(0).heat_flow(0.3)(f).coeffs
        yield g.laplacian(0).shifted_resolvent(shift=0.1)(f).coeffs

    for expected, result in zip(quantities(ref), quantities(dg)):
        assert result.device == device and result.dtype == points.dtype
        np.testing.assert_allclose(result.detach().cpu(), expected, atol=1e-8, rtol=1e-6)
    loss = dg.norm(dg.grad(dg.function(points[:, 0]))) + dg.hessian.weak.square().sum()
    loss.backward()
    assert points.grad.isfinite().all() and points.grad.norm() > 0


def test_training_objective_gradcheck(device):
    x = torch.tensor(
        [[0.1], [0.25], [0.6], [1.0]], device=device, dtype=torch.double, requires_grad=True
    )
    width = x.new_tensor(0.45, requires_grad=True)

    def energy(x, width):
        basis = torch.cat((torch.ones_like(x), x), dim=1)
        dg = DG.from_point_cloud(x, fixed_bandwidth=width, function_basis=basis, knn_kernel=3)
        f = Function.from_pointwise_basis(x[:, 0].sin(), dg, alpha=0.01)
        return dg.inner(f, dg.laplacian(0)(f))

    # Gradients from the CPU and GPU add up in either order, which changes the rounding.
    assert torch.autograd.gradcheck(energy, (x, width), nondet_tol=1e-14)


@pytest.mark.parametrize("train", [True, False])
def test_automatic_basis(device, train):
    torch.manual_seed(4)
    x = torch.rand(32, 2, device=device, dtype=torch.double, requires_grad=train)
    dg = DG.from_point_cloud(
        x, knn_kernel=12, n_function_basis=4, fixed_bandwidth=0.4, measure="kernel"
    )
    torch.testing.assert_close(dg.function_space.gram, torch.eye(4, device=device, dtype=x.dtype))
    torch.testing.assert_close(
        dg.function_basis[:, 0], torch.ones_like(x[:, 0]), atol=1e-5, rtol=1e-5
    )
    if train:
        loss = dg.laplacian(0).weak.trace()
        loss.backward()
        assert x.grad.isfinite().all()


def test_automatic_basis_is_reproducible(device):
    # Rebuilding the basis from the same points must agree.
    torch.manual_seed(5)
    x = torch.rand(300, 2, device=device, dtype=torch.double)
    spectra = []
    for seed in (0, 1):
        torch.manual_seed(seed)  # the solver must not depend on the global seed
        dg = DG.from_point_cloud(x, n_function_basis=20)
        spectra.append(dg.laplacian(1).spectrum(eigvals_only=True)[:5])
    torch.testing.assert_close(spectra[0], spectra[1], rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_automatic_basis_solves_the_eigenproblem(device, dtype):
    from diffusion_geometry.core.diffusion.eigenvectors import leading_eigenvectors

    # A walk on a cycle, whose leading modes come in pairs with small gaps.
    n, count = 600, 50
    i = torch.arange(n, device=device)
    edges = torch.stack((torch.cat((i, i)), torch.cat(((i + 1) % n, (i - 1) % n))))
    values = torch.full((2 * n,), 0.5, dtype=dtype, device=device)
    walk = torch.sparse_coo_tensor(edges, values, (n, n)).coalesce()
    vectors = leading_eigenvectors(walk, count)
    frequencies = ((torch.arange(count, device=device) + 1) // 2).to(dtype)
    exact = torch.cos(2 * torch.pi * frequencies / n)
    tolerance = 200 * torch.finfo(dtype).eps
    eye = torch.eye(count, dtype=dtype, device=device)
    torch.testing.assert_close(vectors.T @ vectors, eye, atol=tolerance, rtol=0)
    torch.testing.assert_close(walk @ vectors, vectors * exact, atol=tolerance, rtol=0)


def test_graph_and_maps(device):
    edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], device=device)
    x = torch.arange(3.0, device=device)[:, None].requires_grad_()
    dg = DG.from_edges(edges, immersion_coords=x, measure="degree")
    lap = dg.laplacian(0)
    torch.testing.assert_close(lap.spectrum(eigvals_only=True), x.new_tensor([0.0, 1.0, 2.0]))
    flip = IndexMap(dg, dg, [2, 1, 0])
    torch.testing.assert_close(flip.fibre_average(x), x.flip(0))
    torch.testing.assert_close(flip.function_pullback()(dg.function(x.T)).coeffs, x.T.flip(1))
    v = dg.vector_field(torch.ones_like(x))
    torch.testing.assert_close(flip.differential(v), -torch.ones_like(x) / 2)
    torch.testing.assert_close(flip.form_pullback().matrix, -torch.eye(3, device=device).flip(0))
    dg.norm(dg.grad(dg.function(x[:, 0]))).backward()
    assert x.grad.isfinite().all()


def test_sparse_input_and_kernel_gradients(device):
    p = torch.tensor([[0.1, 0.9], [0.6, 0.4]], device=device, requires_grad=True)
    x = torch.eye(2, device=device)
    dg = DG.from_sparse_matrix(p.to_sparse(), x, use_mean_centres=True, measure="kernel")
    local = dg.cache.gamma_functions
    expected = torch.einsum("i,ijk->jk", dg.measure, local)
    torch.testing.assert_close(dg.laplacian(0).weak, expected)
    expected.trace().backward()
    assert p.grad.isfinite().all() and p.grad.norm() > 0


def test_geometry_cache_is_collectable():
    dg = DG.from_edges(torch.tensor([[0, 1], [1, 0]]))
    dg.laplacian(1)
    reference = weakref.ref(dg)
    del dg
    gc.collect()
    assert reference() is None


def test_sparse_walk_locality(device):
    from scipy import sparse

    from diffusion_geometry import SparseWalk

    weights = torch.tensor(
        [[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
        device=device,
        dtype=torch.double,
        requires_grad=True,
    )
    rho = [1.0, 2.0, 0.7]
    walk = SparseWalk(weights.to_sparse(), adjacency=True, bandwidths=rho)
    ref = SparseWalk(sparse.csr_matrix(weights.detach().cpu()), adjacency=True, bandwidths=rho)
    f = weights.new_tensor([1.0, 4.0, 7.0], requires_grad=True)
    h = weights.new_tensor([3.0, 1.0, 5.0])
    for rows in (None, [1, 0, 1], [2]):
        for method, args in (("generator", [f]), ("gamma", [f, h]), ("gamma2", [f, h])):
            result = getattr(walk, method)(*args, rows=rows)
            expected = getattr(ref, method)(*[v.detach().cpu().numpy() for v in args], rows=rows)
            np.testing.assert_allclose(result.detach().cpu(), expected, atol=1e-12)
    walk.gamma2(f).sum().backward()
    assert f.grad.isfinite().all() and weights.grad.isfinite().all()


def test_directed_complex(device):
    from scipy import sparse

    from diffusion_geometry import GraphComplex

    a = torch.tensor(
        [[0.0, 1.0, 2.0, 3.0], [1.0, 0.0, 4.0, 0.0], [2.0, 4.0, 0.0, 5.0], [3.0, 0.0, 5.0, 0.0]],
        device=device,
        dtype=torch.double,
    )
    ref = GraphComplex.from_adjacency(sparse.csr_matrix(a.cpu()))
    graph = GraphComplex.from_adjacency(a.to_sparse())
    for k in (0, 1, 2):
        np.testing.assert_allclose(graph.weights[k].cpu(), ref.weights[k])
        np.testing.assert_allclose(
            graph.laplacian(k).to_dense().cpu(), ref.laplacian(k).toarray(), atol=1e-12
        )
    for mapping in ([2, 1, 0, 3], [0, 0, 0, 1]):
        for result, expected in zip(
            graph.pullback_matrices(graph, mapping), ref.pullback_matrices(ref, mapping)
        ):
            np.testing.assert_array_equal(result.to_dense().cpu(), expected.toarray())


def test_curvature_and_higher_forms(device):
    torch.manual_seed(31)
    x = torch.randn(28, 3, device=device, dtype=torch.double, requires_grad=True)
    basis = torch.randn(28, 5, device=device, dtype=x.dtype)
    dg = DG.from_point_cloud(
        x, knn_kernel=12, n_coefficients=2, fixed_bandwidth=1.0, function_basis=basis
    )
    v, w = [dg.grad(dg.function(x[:, k])) for k in (0, 1)]
    curvature = dg.sectional_curvature(v, w)
    two_form = dg.d(1)(v.flat())
    loss = curvature.square().mean() + two_form.to_ambient().square().mean()
    loss.backward()
    assert x.grad.isfinite().all() and x.grad.norm() > 0


def test_up_laplacian_with_singular_minors(device):
    # Orthonormal coordinates at each point make every off-diagonal minor zero.
    from diffusion_geometry.operators import up_delta_weak

    n, d, n1 = 5, 4, 3
    generator = torch.Generator().manual_seed(0)
    gradients = torch.randn(n, n1, d, dtype=torch.float64, generator=generator).to(device)
    gradients.requires_grad_()
    gamma_coords = torch.eye(d, dtype=torch.float64, device=device).expand(n, d, d)
    pairs = torch.combinations(torch.arange(d))
    compound = torch.eye(len(pairs), dtype=torch.float64, device=device).expand(n, -1, -1)
    measure = torch.full((n,), 1 / n, dtype=torch.float64, device=device)
    weak = up_delta_weak(
        gradients @ gradients.mT, gradients.mT, gamma_coords,
        compound, gamma_coords, measure, 2, n1,
    )
    # |dφ ∧ dx_J|² = |dφ|² minus its components along J.
    components = gradients[:, :, pairs.to(device)].square().sum(-1)
    expected = (gradients.square().sum(-1)[:, :, None] - components).mean(0).flatten()
    torch.testing.assert_close(weak.diag(), expected)
    (derivative,) = torch.autograd.grad(weak.trace(), gradients)
    assert torch.isfinite(derivative).all()


def test_repeated_training_steps(device):
    x = torch.tensor([[0.0], [0.25], [0.7], [1.0]], device=device, requires_grad=True)
    optimizer = torch.optim.SGD([x], lr=0.001)
    for _ in range(3):
        optimizer.zero_grad()
        basis = torch.cat((torch.ones_like(x), x), dim=1)
        dg = DG.from_point_cloud(x, fixed_bandwidth=0.4, function_basis=basis)
        f = dg.function(x[:, 0])
        loss = dg.inner(f, dg.laplacian(0)(f))
        loss.backward()
        assert x.grad.isfinite().all()
        optimizer.step()


def test_neighbour_search_with_large_common_offset(device):
    from diffusion_geometry.core import knn_graph

    torch.manual_seed(42)
    points = 1000 + torch.rand(256, 3, device=device)
    distances, neighbours = knn_graph(points, 8)
    torch.testing.assert_close(neighbours[:, 0], torch.arange(len(points), device=device))
    reference = torch.cdist(points, points, compute_mode="donot_use_mm_for_euclid_dist")
    torch.testing.assert_close(distances, reference.topk(8, largest=False).values)


def test_graph_energy_with_multiple_edge_blocks(device):
    edges = torch.tensor([[0, 1, 2, 0, 2, 1], [1, 0, 0, 2, 1, 2]], device=device)
    p = torch.tensor([0.4, 0.3, 0.7, 0.8, 0.6, 0.2], device=device, requires_grad=True)
    x = torch.randn(3, 2, device=device, requires_grad=True)
    dg = DG.from_graph_kernel(edges, p, x, function_basis=x, use_mean_centres=True)
    direct = dg.laplacian(0).weak
    local = torch.einsum("i,ijk->jk", dg.measure, dg.cache.gamma_functions)
    torch.testing.assert_close(local, direct)
    torch.testing.assert_close(
        torch.autograd.grad(local.sum(), (x, p)), torch.autograd.grad(direct.sum(), (x, p))
    )


def test_nearest_neighbours_with_one_distant_outlier(device):
    from diffusion_geometry.core import knn_graph

    x = torch.arange(101, device=device, dtype=torch.float32)[:, None] / 1000
    x[-1] = 1000
    distances, ids = knn_graph(x, 5)
    torch.testing.assert_close(ids[:, 0], torch.arange(len(x), device=device))
    assert (distances.diff(dim=1) >= 0).all()


@pytest.mark.parametrize("mean", [False, True])
def test_edge_pairing_matches_outer_products(device, mean):
    from diffusion_geometry.core.diffusion.carre_du_champ import carre_du_champ_graph

    # Unsorted edges, unequal degrees, one empty row and one high-degree row.
    edges = torch.tensor(
        [[0, 2, 1, 3, 0, 1, 2, 0, 1, 2], [1, 0, 1, 1, 3, 1, 0, 1, 1, 1]], device=device
    )
    p = torch.bincount(edges[1])[edges[1]].double().reciprocal().requires_grad_()
    x = torch.randn(4, 2, 3, dtype=p.dtype, device=device, requires_grad=True)
    y = torch.randn(4, 4, dtype=p.dtype, device=device, requires_grad=True)

    def outer_products():
        source, target = edges
        dx, dy = x[source] - x[target], y[source] - y[target]
        if mean:
            zeros = [z.new_zeros(z.shape) for z in (x, y)]
            means = [
                zero.index_add(0, target, torch.einsum("e,e...->e...", p, z[source]))
                for zero, z in zip(zeros, (x, y))
            ]
            dx, dy = x[source] - means[0][target], y[source] - means[1][target]
        products = torch.einsum("e,eab,ec->eabc", p, dx, dy) / 2
        return products.new_zeros(4, 2, 3, 4).index_add(0, target, products)

    def with_gradients(z):
        return z, torch.autograd.grad(z.square().sum(), (x, y, p))

    packed = carre_du_champ_graph(x, y, p, edges, use_mean_centres=mean)
    torch.testing.assert_close(with_gradients(packed), with_gradients(outer_products()))


def test_triangle_order_on_a_hub_graph(device):
    from diffusion_geometry.graph_complex import _triangles as triangles

    n = 10001
    hub = n // 2
    vertices = torch.arange(n, device=device)
    spokes = torch.stack((vertices[vertices != hub], torch.full((n - 1,), hub, device=device)), 1)
    edges = spokes.sort(1).values
    assert triangles(edges, n).shape == (0, 3)
    edges = torch.cat((edges, edges.new_tensor([[1, 3], [2, 4], [6, n - 1]])))
    edges = edges[(edges[:, 0] * n + edges[:, 1]).argsort()]
    expected = edges.new_tensor([[1, 3, hub], [2, 4, hub], [6, hub, n - 1]])
    torch.testing.assert_close(triangles(edges, n), expected)


def test_heat_flow_gradients_at_repeated_modes(device):
    # Two identical components give double eigenvalues at both 0 and 2.
    edges = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], device=device)
    rates = torch.ones(4, device=device, dtype=torch.double, requires_grad=True)
    coords = torch.eye(4, device=device, dtype=rates.dtype)

    def diffuse(p):
        dg = DG.from_graph_kernel(edges, p, coords)
        return dg.laplacian(0).heat_flow(0.4).matrix

    expected = torch.block_diag(
        *([torch.tensor([[1.0, -1.0], [-1.0, 1.0]], device=device, dtype=rates.dtype)] * 2)
    )
    torch.testing.assert_close(diffuse(rates), torch.linalg.matrix_exp(-0.4 * expected))
    assert torch.autograd.gradcheck(diffuse, (rates,), fast_mode=True)


@pytest.mark.parametrize("kind", ["array", "list", "tensor"])
def test_complex_signals_on_real_trials(device, kind):
    dg = DG.from_edges(torch.tensor([[1, 0], [0, 1]], device=device))
    z = np.array([1 + 2j, 3 - 4j], dtype=np.complex64)
    expected = torch.tensor(z, device=device)
    values = {"array": z, "list": z.tolist(), "tensor": expected}[kind]
    f = Function.from_coeffs(values, dg)
    torch.testing.assert_close(f.to_pointwise_basis(), expected, check_dtype=False)
    torch.testing.assert_close(dg.function(values).coeffs, expected, check_dtype=False)
    applied = dg.laplacian(0)(f)
    torch.testing.assert_close(applied.coeffs, expected - expected.flip(0), check_dtype=False)
    # (Δ + θ) undoes the shifted solve on the real and imaginary parts.
    solution = dg.laplacian(0).shifted_resolvent(shift=0.1)(f)
    recovered = dg.laplacian(0)(solution).coeffs + 0.1 * solution.coeffs
    torch.testing.assert_close(recovered, expected, check_dtype=False)


def test_untracked_search_stays_within_its_blocks():
    from diffusion_geometry.core import knn_graph

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x = torch.randn(8192, 512, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    knn_graph(x, 32)
    # Gathering the coordinates of all neighbours would take 512 MiB.
    assert torch.cuda.max_memory_allocated() - before < 256 * 1024**2


@pytest.mark.parametrize("k", [0, 1, 2])
def test_float32_laplacians_have_real_spectra(device, k):
    # Rounding must not send a self-adjoint operator to the non-symmetric solver.
    x = torch.randn(2000, 3, generator=torch.Generator().manual_seed(0)).to(device)
    laplacian = DG.from_point_cloud(x, n_function_basis=30).laplacian(k)
    values, forms = laplacian.spectrum()
    assert laplacian.is_self_adjoint
    assert values.dtype == forms.coeffs.dtype == torch.float32
    assert (values.diff() >= 0).all()


def test_small_dense_solves_keep_gradients(device):
    from diffusion_geometry._array import eigh

    x = torch.randn(4, 4, dtype=torch.double, device=device, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a: eigh(a + a.T)[0], x)


@pytest.mark.filterwarnings("error:The eigenfunction basis")
def test_eigensolver_stops_when_rounding_stalls():
    from diffusion_geometry.core.diffusion.eigenvectors import leading_eigenvectors

    class NoisyProducts:
        """A diagonal matrix whose products have errors well above the tolerance."""

        dtype, device = torch.float32, torch.device("cpu")
        eigenvalues = torch.linspace(-1, 1, 400)
        calls = 0

        def __len__(self):
            return len(self.eigenvalues)

        def __matmul__(self, block):
            self.calls += 1
            return self.eigenvalues[:, None] * block + 1e-6 * torch.randn_like(block)

        @classmethod
        def __torch_function__(cls, function, types, args, kwargs):
            assert function is torch.Tensor.addmm_
            out, matrix, block = args
            return out.mul_(kwargs["beta"]).add_(matrix @ block, alpha=kwargs["alpha"])

    torch.manual_seed(0)
    matrix = NoisyProducts()
    vectors = leading_eigenvectors(matrix, 10)
    exact = torch.eye(400)[:, -10:].flip(1)
    torch.testing.assert_close(vectors.abs(), exact, atol=1e-3, rtol=0)
    assert matrix.calls < 400


def test_inverse_of_a_non_symmetric_operator(device):
    from diffusion_geometry.operators import LinearOperator

    x = torch.eye(2, dtype=torch.double, device=device)
    space = DG.from_point_cloud(x, knn_kernel=2, function_basis=x).function_space
    matrix = x.new_tensor([[1.0, 1.0], [0.0, 2.0]])
    inverse = LinearOperator(space, space, strong_matrix=matrix).inverse().matrix
    torch.testing.assert_close(inverse.real, torch.linalg.inv(matrix))


def test_scalar_curvature_matches_numpy(device):
    from methods.curvature import scalar_curvature

    x = np.random.default_rng(3).normal(size=(40, 3))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    points = torch.tensor(x, device=device, requires_grad=True)
    options = dict(knn_kernel=12, function_basis=x)
    curvature = scalar_curvature(DG.from_point_cloud(points, **options), 2)
    expected = scalar_curvature(DG.from_point_cloud(x, **options), 2)
    np.testing.assert_allclose(curvature.detach().cpu(), expected, rtol=1e-6)
    curvature.square().mean().backward()
    assert points.grad.isfinite().all() and points.grad.norm() > 0


def test_complex_fields_and_operators_match_numpy(device):
    rng = np.random.default_rng(8)
    x = rng.normal(size=(40, 3))
    options = dict(knn_kernel=12, fixed_bandwidth=1.5, function_basis=np.c_[np.ones(40), x])

    def quantities(dg):
        f = 1j * dg.function(x[:, 0]) + dg.function(x[:, 1]) + 1j
        X = dg.grad(f)
        laplacian = dg.laplacian(0)
        yield f.norm(), f.pointwise_norm(), dg.inner(f, dg.function(x[:, 1]))
        yield f.d()(X), dg.lie_bracket(X, X.real).coeffs, X.to_ambient()
        yield X.operator.matrix, dg.hessian(f)(X, X)
        yield (1j * laplacian)(f).coeffs, (1j * laplacian).adjoint.matrix
        yield laplacian.shifted_resolvent(shift=0.1)(f).coeffs, laplacian.heat_flow(0.1)(f).coeffs
        yield (dg.vector_field(1j * dg.immersion_coords, mode="reconstruct").coeffs,
               IndexMap(dg, dg, np.arange(40)).differential(X))

    expected = quantities(DG.from_point_cloud(x, **options))
    results = quantities(DG.from_point_cloud(torch.tensor(x, device=device), **options))
    for group, torch_group in zip(expected, results):
        for value, result in zip(group, torch_group):
            np.testing.assert_allclose(torch.as_tensor(result).cpu(), value, atol=1e-10)


def test_inverse_of_a_real_operator_applies_to_real_fields(device):
    from diffusion_geometry.operators import LinearOperator

    dg = DG.from_edges(torch.tensor([[0, 1], [1, 0]], device=device), measure=[1.0, 1.0])
    op = LinearOperator(
        dg.function_space, dg.function_space, weak_matrix=dg.measure.new_tensor([[1, 1], [0, 2]])
    )
    f = dg.function([1.0, 2.0])
    torch.testing.assert_close(op(op.inverse()(f)).coeffs, f.coeffs)


def test_eigensolver_separates_eigenvalues_close_to_one(device):
    # The lazy walk on a cycle has eigenvalues cos²(πj/n), and 75 of them are above 0.9997.
    from diffusion_geometry.core.diffusion.eigenvectors import leading_eigenvectors

    n, count = 8000, 49
    i = torch.arange(n)
    steps = torch.stack((torch.cat((i, i, i)), torch.cat((i, (i + 1) % n, (i - 1) % n))))
    weights = torch.tensor([0.5, 0.25, 0.25]).repeat_interleave(n)
    walk = torch.sparse_coo_tensor(steps, weights, (n, n)).to_sparse_csr().to(device)
    basis = leading_eigenvectors(walk, count).double().cpu()
    angles = 2 * torch.pi / n * i.double()[:, None] * torch.arange(count // 2 + 1)
    waves = torch.linalg.qr(torch.cat((angles.cos(), angles[:, 1:].sin()), 1)).Q
    assert torch.linalg.svdvals(waves.T @ basis).min() > 0.9999


def test_eigensolver_with_more_components_than_functions(device):
    # 30 separate pairs have 30 eigenvalues equal to 1.
    i = torch.arange(60, device=device)
    kernel = torch.full((60, 2), 0.5, device=device, dtype=torch.double)
    nbrs = torch.stack((i, i ^ 1), dim=1)
    coords = torch.randn(60, 2, device=device, dtype=torch.double)
    dg = DG.from_knn_kernel(nbrs, kernel, coords, n_function_basis=5)
    torch.testing.assert_close(dg.laplacian(0).weak, torch.zeros_like(dg.laplacian(0).weak))


def test_symmetric_kernel_agrees_between_builders(device):
    from diffusion_geometry.core.diffusion import build_symmetric_kernel_matrix

    rng = np.random.default_rng(0)
    nbrs = rng.integers(0, 60, (60, 9))  # with repeated neighbours
    p = rng.random((60, 9))
    dense = np.zeros((60, 60))
    np.add.at(dense, (np.arange(60)[:, None], nbrs), p)
    dense = (dense + dense.T) / 2
    p, index = torch.as_tensor(p, device=device), torch.as_tensor(nbrs, device=device)
    matrices = [
        build_symmetric_kernel_matrix(p.cpu().numpy(), nbrs)[0].toarray(),
        build_symmetric_kernel_matrix(p, index)[0].toarray(),
        build_symmetric_kernel_matrix(p.requires_grad_(), index)[0].detach().to_dense().cpu(),
    ]
    for matrix in matrices:
        np.testing.assert_allclose(matrix, dense, atol=1e-14)

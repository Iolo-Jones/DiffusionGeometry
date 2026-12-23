from __future__ import annotations

from functools import cached_property, partial
from math import comb
from typing import Optional, Union

import numpy as np
from opt_einsum import contract

from diffusion_geometry import operators, tensors
from diffusion_geometry._array import (
    arange,
    asarray,
    eye,
    index_sum,
    indices,
    integrate,
    is_torch,
    namespace,
    row_blocks,
    sqrt_nonnegative,
)
from diffusion_geometry.core import (
    ImmersedMarkovTriple,
    SymmetricKernelConstructor,
    carre_du_champ_graph,
    carre_du_champ_knn,
    knn_graph,
    markov_chain,
    integrated_energy,
    regularise_diffusion,
)
from diffusion_geometry.core.diffusion.regularise import bandlimit_projection
from diffusion_geometry.core.diffusion.symmetric_kernel import integration_weights
from diffusion_geometry.utils.batch_utils import compatible_batches

from .cache import cache_by_degree


class DiffusionGeometry:
    """
    A diffusion geometry framework for discrete data.

    This class provides a global coordinate-free representation of differential
    operators (Laplacian, exterior derivative, Hessian, etc.) by expanding all
    objects in a basis of coefficient functions {φ_i} and the derivatives of
    the immersion/embedding coordinates.

    Given coefficient functions {φ_i} of the Laplacian (ordered by ascending
    eigenvalues), the Dirichlet energy E(φ_i) increases with i. Restricting to
    the first n_coefficients allows for a low-rank approximation of the
    geometric structures.

    The Markov kernel decides how the random walk moves, which defines the
    carré du champ Γ. The measure μ decides how much each point counts in an
    integral, such as the energy ∫ Γ(f, f) dμ = ∑_p μ_p Γ(f, f)(p). Every
    constructor uses the uniform measure μ_p = 1/n by default.
    """

    def __init__(
        self,
        triple: ImmersedMarkovTriple,
        **kwargs,
    ) -> None:
        """
        Initialize the DiffusionGeometry object.

        Parameters
        ----------
        triple : ImmersedMarkovTriple
            The underlying Markov triple containing the kernel, measure, function basis, and immersion coordinates.
        **kwargs : dict, optional
            Additional configuration parameters:
            - n_coefficients (int, optional): Number of coefficients for tensor expansions.
              Defaults to n_function_basis.
            - rcond (float, default=1e-5): Cutoff for spectral operations.
        """
        self.triple = triple
        self.rcond = float(kwargs.get("rcond", 1e-5))
        self.n_function_basis = self.triple.n_function_basis

        # Determine n_coefficients
        n_coefficients = kwargs.get("n_coefficients")
        self.n_coefficients = (
            int(n_coefficients) if n_coefficients is not None else self.n_function_basis
        )
        self.n_coefficients = min(self.n_coefficients, self.n_function_basis)

        # Cache for all the reused objects
        from diffusion_geometry.core import DiffusionGeometryCache

        self.cache = DiffusionGeometryCache(self.triple)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DiffusionGeometry):
            return NotImplemented
        return self is other

    def __hash__(self) -> int:
        return id(self)

    # -------------------------------------------------------------------------
    # Properties
    # -------------------------------------------------------------------------

    @property
    def n(self) -> int:
        return self.triple.n

    @property
    def dim(self) -> int:
        return self.triple.dim

    @property
    def immersion_coords(self) -> np.ndarray:
        return self.triple.immersion_coords

    @property
    def function_basis(self) -> np.ndarray:
        return self.triple.function_basis

    @property
    def measure(self):
        """Mass μᵢ of each sample point, in the same order as the data."""
        return self.triple.measure

    @property
    def _regularise(self):
        return self.triple.regularise

    # -------------------------------------------------------------------------
    # Constructors from different data sources
    # -------------------------------------------------------------------------

    @classmethod
    def from_knn_kernel(
        cls,
        nbr_indices: np.ndarray,
        kernel: np.ndarray,
        immersion_coords: np.ndarray,
        **kwargs,
    ) -> "DiffusionGeometry":
        """
        Construct from a precomputed kernel defined on a neighbour graph.

        Parameters
        ----------
        nbr_indices : np.ndarray
            Indices of the k-nearest neighbours for each point.
        kernel : np.ndarray
            The kernel weights for the edges defined by nbr_indices.
        immersion_coords : np.ndarray
            Coordinates of the data points.
        **kwargs : dict, optional
            Additional configuration parameters:
            - bandwidths (np.ndarray, optional): Bandwidths for the kernel.
            - n_function_basis (int, default=50): Number of coefficient functions to compute.
            - n_coefficients (int, optional): Number of coefficients for tensor expansions.
            - regularisation_method (str, default="diffusion"): Method for regularisation
              ('diffusion', 'bandlimit', or 'none').
            - rcond (float, default=1e-5): Cutoff for spectral operations.
            - measure: "uniform" (default), "kernel" for normalised degrees
              of (P + Pᵀ)/2, or one nonnegative mass per point.
            - function_basis (np.ndarray, optional): Precomputed basis of coefficient functions.
            - use_mean_centres (bool, default=True): Whether to use mean centering for CDC.
        """
        bandwidths = kwargs.get("bandwidths")
        n_function_basis = kwargs.get("n_function_basis", 50)
        n_coefficients = kwargs.pop("n_coefficients", None)
        regularisation_method = kwargs.get("regularisation_method", "diffusion")
        rcond = kwargs.pop("rcond", 1e-5)
        measure = kwargs.get("measure")
        function_basis = kwargs.get("function_basis")
        use_mean_centres = kwargs.get("use_mean_centres", True)
        data_matrix = kwargs.get("data_matrix")

        like = kernel if is_torch(kernel) else immersion_coords
        if is_torch(like) and not like.is_floating_point():
            like = like.float()
        kernel = asarray(kernel, like)
        if data_matrix is not None:
            data_matrix = asarray(data_matrix, kernel)
        bandwidths = asarray(bandwidths, kernel) if bandwidths is not None else None

        # Resolve any missing data using SymmetricKernelConstructor
        constructor = SymmetricKernelConstructor(
            nbr_indices=nbr_indices,
            kernel=kernel,
        )
        nbr_indices = constructor.nbr_indices
        measure = constructor.resolve_measure(measure)
        function_basis = constructor.resolve_function_basis(
            n_function_basis, function_basis
        )

        # Kernel eigenfunctions need not be orthonormal for the chosen μ.
        # Build the weighted projection once for all bandlimited signals.
        if regularisation_method == "bandlimit":
            regularise = bandlimit_projection(function_basis, measure)
        elif regularisation_method == "diffusion":
            regularise = partial(
                regularise_diffusion, kernel=kernel, nbr_indices=nbr_indices
            )
        elif regularisation_method == "none":
            regularise = None
        else:
            raise ValueError(f"Unknown regularisation method: {regularisation_method}")

        immersion_regularise = regularise if regularise is not None else asarray
        immersion_coords = constructor.resolve_immersion(
            immersion_regularise, data_matrix, immersion_coords
        )

        # Define carré du champ
        cdc = partial(
            carre_du_champ_knn,
            diffusion_kernel=kernel,
            nbr_indices=nbr_indices,
            bandwidths=bandwidths,
            use_mean_centres=use_mean_centres,
        )

        triple = ImmersedMarkovTriple(
            function_basis=function_basis,
            measure=measure,
            carre_du_champ=cdc,
            energy=partial(
                integrated_energy, kernel=kernel, neighbours=nbr_indices,
                bandwidths=bandwidths, use_mean_centres=use_mean_centres,
            ),
            immersion_coords=immersion_coords,
            data_matrix=data_matrix,
            regularise=regularise,
        )

        return cls(
            triple=triple,
            n_coefficients=n_coefficients,
            rcond=rcond,
            **kwargs,
        )

    @classmethod
    def from_knn_graph(
        cls,
        nbr_indices: np.ndarray,
        nbr_distances: np.ndarray,
        fixed_bandwidth: Optional[float] = None,
        **kwargs,
    ) -> "DiffusionGeometry":
        """
        Construct from a pre-built neighbour graph and coordinates.

        Parameters
        ----------
        nbr_indices : np.ndarray
            Indices of the k-nearest neighbours.
        nbr_distances : np.ndarray
            Distances to the k-nearest neighbours.
        **kwargs : dict, optional
            Additional configuration parameters:
            - immersion_coords (np.ndarray, optional): Coordinates of the data points.
            - n_function_basis (int, default=50): Number of coefficient functions.
            - n_coefficients (int, optional): Number of coefficients.
            - regularisation_method (str, default='diffusion'): Regularisation method.
            - c (float, default=0.0): Parameter for Markov chain construction.
            - bandwidth_variability (float, default=-0.5): Parameter for bandwidth variability.
            - knn_bandwidth (int, default=8): Number of neighbours for bandwidth estimation.
            - fixed_bandwidth (float, optional): Explicit Gaussian length scale.
            - rcond (float, default=1e-5): Cutoff for spectral operations.
            - measure: "uniform" (default), "kernel" for normalised degrees
              of (P + Pᵀ)/2, or one nonnegative mass per point.
            - function_basis (np.ndarray, optional): Precomputed basis of coefficient functions.
            - use_mean_centres (bool, default=True): Whether to use mean centering.
        """
        if is_torch(nbr_distances):
            nbr_indices = indices(nbr_indices, nbr_distances)
        kernel, bandwidths = markov_chain(
            nbr_distances=nbr_distances,
            nbr_indices=nbr_indices,
            c=kwargs.get("c", 0.0),
            bandwidth_variability=kwargs.get("bandwidth_variability", -0.5),
            knn_bandwidth=kwargs.get("knn_bandwidth", 8),
            fixed_bandwidth=fixed_bandwidth,
        )
        immersion_coords = kwargs.pop("immersion_coords", None)

        return cls.from_knn_kernel(
            nbr_indices=nbr_indices,
            kernel=kernel,
            bandwidths=bandwidths,
            immersion_coords=immersion_coords,
            **kwargs,
        )

    @classmethod
    def from_point_cloud(
        cls,
        data_matrix: np.ndarray,
        fixed_bandwidth: Optional[float] = None,
        **kwargs,
    ) -> "DiffusionGeometry":
        """
        Construct a diffusion geometry instance directly from raw data.

        Parameters
        ----------
        data_matrix : NumPy array or torch tensor
            The input data matrix (n_samples, n_features). Torch operations
            follow its device. Neighbour selection is discrete. Gradients
            flow through distances on the selected graph.
        **kwargs : dict, optional
            Additional configuration parameters:
            - n_function_basis (int, default=50): Number of coefficient functions.
            - n_coefficients (int, optional): Number of coefficients.
            - immersion_coords (np.ndarray, optional): Explicit coordinates if different from data.
            - knn_kernel (int, default=32): Number of neighbours for graph construction.
            - knn_backend (str, default="native"): Set to "keops" to fuse
              torch distance computation and neighbour selection with PyKeOps.
            - knn_block_size (int, optional): Query rows per native torch distance block.
              The default targets at most 64 MiB for the distance table.
            - function_basis (array, optional): Supply an (n, m) trial matrix
              to bypass the eigenproblem. Recommended for large training runs.
            - c (float, default=0.0): Parameter for Markov chain construction.
            - bandwidth_variability (float, default=-0.5): Parameter for bandwidth variability.
            - knn_bandwidth (int, default=8): Number of neighbours for bandwidth estimation.
            - fixed_bandwidth (float, optional): Explicit Gaussian length scale.
            - regularisation_method (str, default='diffusion'): Regularisation method.
            - rcond (float, default=1e-5): Cutoff for spectral operations.
            - measure: "uniform" (default), "kernel" for normalised degrees
              of (P + Pᵀ)/2, or one nonnegative mass per point.
            - use_mean_centres (bool, default=True): Whether to use mean centering.
        """
        if is_torch(data_matrix) and not data_matrix.is_floating_point():
            raise TypeError("Point clouds require real floating-point tensors.")
        nbr_distances, nbr_indices = knn_graph(
            data_matrix=data_matrix,
            knn_kernel=kwargs.get("knn_kernel", 32),
            block_size=kwargs.get("knn_block_size"),
            backend=kwargs.get("knn_backend", "native"),
        )
        kwargs["data_matrix"] = data_matrix

        return cls.from_knn_graph(
            nbr_indices=nbr_indices,
            nbr_distances=nbr_distances,
            fixed_bandwidth=fixed_bandwidth,
            **kwargs,
        )

    @classmethod
    def from_sparse_matrix(
        cls,
        sparse_matrix,
        immersion_coords: np.ndarray,
        **kwargs,
    ) -> "DiffusionGeometry":
        """
        Construct from a SciPy sparse matrix or a torch sparse tensor.

        This method acts as a bridge for graph libraries that output
        scipy.sparse matrices (like MAGIC or graphtools).

        Parameters
        ----------
        sparse_matrix : scipy.sparse matrix
            The sparse matrix representing the graph kernel/adjacency.
        immersion_coords : np.ndarray
            Coordinates of the nodes.
        **kwargs : dict, optional
            As in from_graph_kernel. By default each vertex has mass 1/n.
            With measure="kernel", masses are proportional to column sums.
        """
        if is_torch(sparse_matrix):
            coo = sparse_matrix.to_sparse_coo().coalesce()
            edge_index = coo.indices().flip(0)
            return cls.from_graph_kernel(edge_index, coo.values(), immersion_coords, **kwargs)
        coo = sparse_matrix.tocoo()
        # Sparse kernels are typically stored as K[i, j] where i is the point
        # at which local expectations are evaluated and j is the neighbour.
        # The graph carré du champ expects edges encoded as (source=j, target=i),
        # so we transpose the sparse (row, col) convention into (col, row).
        edge_index = np.vstack((coo.col, coo.row))
        kernel = coo.data

        return cls.from_graph_kernel(
            edge_index=edge_index,
            kernel=kernel,
            immersion_coords=immersion_coords,
            **kwargs,
        )

    @classmethod
    def from_graph_kernel(
        cls,
        edge_index: np.ndarray,
        kernel: np.ndarray,
        immersion_coords: np.ndarray,
        **kwargs,
    ) -> "DiffusionGeometry":
        """
        Construct from a precomputed kernel defined on an arbitrary graph.

        Parameters
        ----------
        edge_index : np.ndarray
            Shape (2, n_edges). Column (j, i) contributes the observation
            at neighbour j to the local average at centre i.
        kernel : np.ndarray
            Transition probabilities Pᵢⱼ in the same order as the edge columns.
        immersion_coords : np.ndarray
            Coordinates of the nodes.
        **kwargs : dict, optional
            Additional configuration parameters:
            - bandwidths (np.ndarray, optional): Bandwidths for the kernel.
            - rcond (float, default=1e-5): Cutoff for spectral operations.
            - measure: "uniform" (default), "kernel" for normalised column
              sums of P, or one nonnegative mass per point.
            - function_basis (np.ndarray, optional): Precomputed basis of coefficient functions.
            - use_mean_centres (bool, default=False): Whether to use mean centering.
        """
        bandwidths = kwargs.get("bandwidths")
        rcond = kwargs.pop("rcond", 1e-5)
        n_coefficients = kwargs.pop("n_coefficients", None)

        measure = kwargs.get("measure")
        function_basis = kwargs.get("function_basis")
        use_mean_centres = kwargs.get("use_mean_centres", False)

        n = immersion_coords.shape[0]
        if is_torch(immersion_coords) or is_torch(kernel):
            like = immersion_coords if is_torch(immersion_coords) else kernel
            if not like.is_floating_point():
                like = kernel if is_torch(kernel) and kernel.is_floating_point() else like.float()
            kernel = asarray(kernel, like)
            immersion_coords = asarray(immersion_coords, like)
            edge_index = indices(edge_index, like)
            if bandwidths is not None:
                bandwidths = asarray(bandwidths, like)
        if isinstance(measure, str) and measure == "kernel":
            # After one step from a uniform start, μⱼ = ∑ᵢ Pᵢⱼ / n.
            column_sums = index_sum(kernel, edge_index[0], n)
            total = column_sums.sum()
            if total <= 0:
                raise ValueError("The kernel measure requires positive total mass.")
            measure = column_sums / total
        measure = integration_weights(n, measure, like=kernel)
        if function_basis is None:
            function_basis = eye(n, kernel)
        function_basis = asarray(function_basis, kernel)

        cdc = partial(
            carre_du_champ_graph, diffusion_kernel=kernel, edge_index=edge_index,
            bandwidths=bandwidths, use_mean_centres=use_mean_centres,
        )

        triple = ImmersedMarkovTriple(
            function_basis=function_basis,
            measure=measure,
            carre_du_champ=cdc,
            energy=partial(
                integrated_energy, kernel=kernel, neighbours=edge_index,
                bandwidths=bandwidths, use_mean_centres=use_mean_centres,
            ),
            immersion_coords=immersion_coords,
        )

        return cls(
            triple=triple,
            n_coefficients=n_coefficients,
            rcond=rcond,
        )

    @classmethod
    def from_edges(
        cls,
        edge_index: np.ndarray,
        **kwargs,
    ) -> "DiffusionGeometry":
        """
        Construct a walk by choosing a neighbour uniformly at each vertex.

        For a path with three vertices the middle vertex has two neighbours.
        The walk chooses each with probability 1/2. The middle vertex has
        mass 1/3 by default, or mass 2 with measure="degree".

        Parameters
        ----------
        edge_index : np.ndarray
            Shape (2, n_edges). Each column (j, i) lists j as a neighbour of i.
            Include both directions for an undirected edge.
        **kwargs : dict, optional
            Additional configuration parameters:
            - measure: "uniform" (default), "degree" for unnormalised
              in-degrees, or one nonnegative mass per vertex.
            - immersion_coords (np.ndarray, optional): Coordinates, defaults to identity.
            - rcond (float, default=1e-5): Cutoff for spectral operations.
            - Other arguments passed to from_graph_kernel.
        """
        immersion_coords = kwargs.pop("immersion_coords", None)

        like = immersion_coords if is_torch(immersion_coords) else edge_index
        edge_index = indices(edge_index, like)
        if immersion_coords is None:
            n = int(edge_index.max()) + 1
        else:
            n = len(immersion_coords)

        # Each of the dᵢ entries with centre i carries probability 1/dᵢ.
        centres = edge_index[1]
        degrees = namespace(edge_index).bincount(centres, minlength=n)
        edge_weights = 1.0 / degrees[centres]
        if immersion_coords is None:
            immersion_coords = eye(n, edge_weights)

        measure = kwargs.get("measure")
        if isinstance(measure, str):
            if measure == "degree":
                kwargs["measure"] = degrees
            elif measure != "uniform":
                raise ValueError("Expected measure='uniform', 'degree', or an array.")

        return cls.from_graph_kernel(
            edge_index=edge_index,
            kernel=edge_weights,
            immersion_coords=immersion_coords,
            **kwargs,
        )

    # -------------------------------------------------------------------------
    # Spaces of functions, vector fields, forms, and tensors
    # -------------------------------------------------------------------------

    @cached_property
    def function_space(self) -> tensors.FunctionSpace:
        """Space of functions."""
        return tensors.FunctionSpace(self)

    @cached_property
    def vector_field_space(self) -> tensors.VectorFieldSpace:
        """Space of vector fields."""
        return tensors.VectorFieldSpace(self)

    @cache_by_degree
    def form_space(
        self, degree: int
    ) -> Union[tensors.FunctionSpace, tensors.FormSpace]:
        """Space of forms."""
        if degree == 0:
            return self.function_space
        return tensors.FormSpace(self, degree)

    @cached_property
    def tensor02_space(self) -> tensors.Tensor02Space:
        """Space of general (0,2)-tensors."""
        return tensors.Tensor02Space(self)

    @cached_property
    def tensor02sym_space(self) -> tensors.Tensor02SymSpace:
        """Space of symmetric (0,2)-tensors."""
        return tensors.Tensor02SymSpace(self)

    # -------------------------------------------------------------------------
    # Integrals over the points
    # -------------------------------------------------------------------------

    def _integrate(self, weak, components):
        """
        The integral over all points of weak(fields), a matrix of products of fields.

        Integrals only need the fields of one block of points at a time. If these
        take more than 1 GiB, we compute them block by block, add up the matrices
        and forget the fields. Otherwise we keep them for the next operator.
        The fields pair up functions φ_i, or this number of tensor components.
        """
        width = max(self.n_function_basis, components) ** 2
        blocks = row_blocks(self.n, width, self.measure, limit=1024**3)
        if len(blocks) == 1:
            return weak(self.cache)
        points = arange(self.n, like=self.measure)
        return sum(weak(self.cache.at(points[block])) for block in blocks)

    # -------------------------------------------------------------------------
    # Riemannian metric and global inner product
    # -------------------------------------------------------------------------

    def g(self, a: "tensors.Tensor", b: "tensors.Tensor") -> np.ndarray:
        """
        Pointwise Riemannian metric of two objects in the same tensor space.

        g_p(a, b)

        Parameters
        ----------
        a, b : Tensor
            Tensors to compute the metric on. They must belong to the same space.

        Returns
        -------
        metric : np.ndarray
            The pointwise Riemannian metric g(a, b) evaluated at each point.
            Shape: [..., n]
        """
        assert a.space == b.space, f"Spaces {a.space} vs {b.space} do not match"
        assert compatible_batches(
            a.batch_shape, b.batch_shape
        ), f"Batch shapes {a.batch_shape} vs {b.batch_shape} are not compatible"
        return a.space.metric_apply(a.coeffs, b.coeffs)

    def pointwise_norm(self, a: "tensors.Tensor") -> np.ndarray:
        """
        Pointwise norm of a tensor field.

        ‖a‖_p = √(g_p(a, a))

        Parameters
        ----------
        a : Tensor
            Tensor object to compute the norm of.

        Returns
        -------
        norm : np.ndarray
            The pointwise norm ‖a‖ evaluated at each data point.
            Shape: [..., n]
        """
        return sqrt_nonnegative(self.g(a, a))

    def inner(
        self, a: "tensors.Tensor", b: "tensors.Tensor"
    ) -> Union[float, np.ndarray]:
        """
        L² inner product of two tensors in the same space.

        ⟨a, b⟩ = ∫ g(a, b) dμ

        Parameters
        ----------
        a, b : Tensor
            Tensors to compute the inner product on. They must belong to the same space.

        Returns
        -------
        inner_product : float or np.ndarray
            The global L² inner product ⟨a, b⟩.
        """
        assert a.space == b.space, f"Spaces {a.space} vs {b.space} do not match"
        assert compatible_batches(
            a.batch_shape, b.batch_shape
        ), f"Batch shapes {a.batch_shape} vs {b.batch_shape} are not compatible"
        result = contract("AB,...A,...B->...", a.space.gram, a.coeffs, b.coeffs)
        if result.ndim == 0 and not is_torch(result):
            return float(result)
        return result

    def norm(self, a: "tensors.Tensor") -> Union[float, np.ndarray]:
        """
        Global L² norm of a tensor field.

        ‖a‖_L² = √(⟨a, a⟩)

        Parameters
        ----------
        a : Tensor
            Tensor object to compute the norm of.

        Returns
        -------
        norm : float or np.ndarray
            The global L² norm ‖a‖.
        """
        return sqrt_nonnegative(self.inner(a, a))

    # -------------------------------------------------------------------------
    # First-order derivatives: d, grad, codifferential, div
    # -------------------------------------------------------------------------

    @cached_property
    def grad(self) -> operators.LinearOperator:
        """
        Gradient mapping functions to vector fields.

        ∇ : A ↦ 𝔛(M)
        f ↦ ∇f
        """
        weak_matrix = self._integrate(
            lambda fields: operators.derivative_weak(
                fields.function_basis,
                fields.gamma_mixed,
                None,
                fields.measure,
                0,
                self.n_coefficients,
            ),
            components=self.dim,
        )
        return operators.LinearOperator(
            domain=self.function_space,
            codomain=self.vector_field_space,
            weak_matrix=weak_matrix,
        )

    @cache_by_degree
    def d(self, k: int) -> operators.LinearOperator:
        """
        Exterior derivative mapping k-forms to (k+1)-forms.

        d : Ωᵏ(M) ↦ Ωᵏ⁺¹(M)
        """
        assert (
            0 <= k < self.dim
        ), f"Exterior derivative undefined for k={k} in dim {self.dim}."
        if k == 0:
            return operators.LinearOperator(
                domain=self.form_space(k),
                codomain=self.form_space(k + 1),
                weak_matrix=self.grad.weak,
            )
        weak_matrix = self._integrate(
            lambda fields: operators.derivative_weak(
                fields.function_basis,
                fields.gamma_mixed,
                fields.gamma_coords_compound(k),
                fields.measure,
                k,
                self.n_coefficients,
            ),
            components=comb(self.dim, k),
        )
        return operators.LinearOperator(
            domain=self.form_space(k),
            codomain=self.form_space(k + 1),
            weak_matrix=weak_matrix,
        )

    @cache_by_degree
    def codifferential(self, k: int) -> operators.LinearOperator:
        """
        Codifferential mapping k-forms to (k-1)-forms.

        δ : Ωᵏ(M) ↦ Ωᵏ⁻¹(M)
        δ = d*
        """
        assert 1 <= k <= self.dim, f"Codifferential undefined for degree k={k}."
        return self.d(k - 1).adjoint

    @cached_property
    def div(self) -> operators.LinearOperator:
        """
        Divergence mapping vector fields to functions.

        div : 𝔛(M) ↦ A
        div = -δ ∘ ♭
        """
        return -self.grad.adjoint

    # -------------------------------------------------------------------------
    # Laplacians
    # -------------------------------------------------------------------------

    @cache_by_degree
    def up_laplacian(self, k: int) -> operators.LinearOperator:
        """
        Up-Laplacian mapping k-forms to k-forms.

        Δ_up = δ d : Ωᵏ(M) ↦ Ωᵏ(M)
        """
        assert 0 <= k <= self.dim, f"Up-Laplacian undefined for degree k={k}."
        space = self.form_space(k)
        if k == self.dim:
            return operators.zero(space)
        if k == 0:
            # Scalar energy needs only Γ(φᵢ, φⱼ), independent of the immersion.
            if self.triple.energy is None:
                weak_matrix = integrate("p,pij->ij", self.measure, self.cache.gamma_functions)
            else:
                weak_matrix = self.triple.energy(self.function_basis, self.measure)
            return operators.LinearOperator(
                domain=space,
                codomain=space,
                weak_matrix=weak_matrix,
            )
        weak_matrix = self._integrate(
            lambda fields: operators.up_delta_weak(
                fields.gamma_coefficients(self.n_coefficients),
                fields.gamma_mixed,
                fields.gamma_coords,
                fields.gamma_coords_compound(k),
                fields.gamma_coords_compound(k - 1) if k > 1 else None,
                fields.measure,
                k,
                self.n_coefficients,
            ),
            components=max(comb(self.dim, k), comb(self.dim, k - 1)),
        )
        return operators.LinearOperator(
            domain=space,
            codomain=space,
            weak_matrix=weak_matrix,
        )

    @cache_by_degree
    def down_laplacian(self, k: int) -> operators.LinearOperator:
        """
        Down-Laplacian mapping k-forms to k-forms.

        Δ_down = d δ : Ωᵏ(M) ↦ Ωᵏ(M)
        """
        assert 0 <= k <= self.dim, f"Down-Laplacian undefined for degree k={k}."
        if k == 0:
            return operators.zero(self.function_space)
        return self.d(k - 1) @ self.codifferential(k)

    @cache_by_degree
    def laplacian(self, k: int) -> operators.LinearOperator:
        """
        Hodge Laplacian mapping k-forms to k-forms.

        Δ = δ d + d δ : Ωᵏ(M) ↦ Ωᵏ(M)
        """
        assert 0 <= k <= self.dim, f"Hodge Laplacian undefined for degree k={k}."
        if k == 0:
            return self.up_laplacian(0)
        if k == self.dim:
            return self.down_laplacian(self.dim)
        return self.up_laplacian(k) + self.down_laplacian(k)

    # -------------------------------------------------------------------------
    # Second-order derivatives: Hessian, Lie bracket, Levi-Civita connection
    # -------------------------------------------------------------------------

    @cached_property
    def hessian(self) -> operators.LinearOperator:
        """
        Hessian operator mapping functions to symmetric (0,2)-tensors.

        Hess : A ↦ Sym²(T*M)
        f ↦ Hess(f) ∇df
        """
        weak_matrix = operators.hessian_02_sym_weak(
            self.triple.function_basis,
            self.cache.hessian_functions,
            self.triple.measure,
            self.n_coefficients,
        )
        return operators.LinearOperator(
            domain=self.function_space,
            codomain=self.tensor02sym_space,
            weak_matrix=weak_matrix,
        )

    @cached_property
    def lie_bracket(self) -> operators.BilinearOperator:
        """
        Lie bracket bilinear operator on vector fields.
        [ ⋅ , ⋅ ] : 𝔛(M) × 𝔛(M) → 𝔛(M)

        [X, Y] acts on functions f as [X, Y](f) = X(Y(f)) - Y(X(f)).
        """
        weak_tensor = operators.lie_bracket_weak(
            self.triple.function_basis,
            self.triple.immersion_coords,
            self.cache.gamma_coords,
            self.triple.measure,
            self.n_coefficients,
            cdc=self.triple.cdc,
        )
        return operators.BilinearOperator(
            domain_a=self.vector_field_space,
            domain_b=self.vector_field_space,
            codomain=self.vector_field_space,
            weak_tensor=weak_tensor,
        )

    @cached_property
    def levi_civita(self) -> operators.LinearOperator:
        """
        Levi-Civita connection mapping vector fields to (0,2)-tensors.

        ∇ : 𝔛(M) ↦ Ω⁰²(M)
        Y ↦ ∇Y

        The induced operator of ∇Y is the standard covariant derivative
        X ↦ ∇ₓY.
        """
        weak_matrix = operators.levi_civita_02_weak(
            self.triple.function_basis,
            self.cache.gamma_mixed,
            self.cache.gamma_coords,
            self.cache.hessian_coords,
            self.triple.measure,
            self.n_coefficients,
        )
        return operators.LinearOperator(
            domain=self.vector_field_space,
            codomain=self.tensor02_space,
            weak_matrix=weak_matrix,
        )

    def riemann_curvature(
        self,
        X: tensors.VectorField,
        Y: tensors.VectorField,
        Z: tensors.VectorField,
        W: tensors.VectorField,
    ) -> np.array:
        """
        Compute the Riemann curvature tensor R(X, Y, Z, W) as a scalar function.

        R(X, Y, Z, W) = g(∇_X ∇_Y Z - ∇_Y ∇_X Z - ∇_[X,Y] Z, W)

        Parameters
        ----------
        X, Y, Z, W : VectorField
            Vector fields to evaluate the Riemann curvature tensor on.

        Returns
        -------
        curvature : np.ndarray, shape (..., n)
            The Riemann curvature tensor evaluated at each data point.
        """
        for V in (X, Y, Z, W):
            if V.space != self.vector_field_space:
                raise ValueError(
                    f"Riemann curvature arguments must be VectorFields, but got {V.space}"
                )
        # g(∇_X(∇_Y(Z)), W) = ∇(∇_Y(Z))(X,W)
        term1 = self.levi_civita(self.levi_civita(Z)(Y))(X, W)
        # g(∇_Y(∇_X(Z)), W) = ∇(∇_X(Z))(Y,W)
        term2 = self.levi_civita(self.levi_civita(Z)(X))(Y, W)
        # g(∇_[X,Y](Z), W) = ∇(Z)([X,Y],W)
        term3 = self.levi_civita(Z)(self.lie_bracket(X, Y), W)
        return term1 - term2 - term3

    def sectional_curvature(
        self, X: tensors.VectorField, Y: tensors.VectorField
    ) -> np.ndarray:
        """
        Compute the sectional curvature K(X, Y) for the plane spanned by X and Y.

        K(X, Y) = R(X, Y, Y, X) / (g(X, X) g(Y, Y) - g(X, Y)²)

        This is positive on a sphere.

        Parameters
        ----------
        X, Y : VectorField
            Vector fields defining the plane.

        Returns
        -------
        K : np.ndarray
            The sectional curvature evaluated at each data point.
            Shape: [..., n]
        """
        for V in (X, Y):
            if V.space != self.vector_field_space:
                raise ValueError(
                    f"Sectional curvature arguments must be VectorFields, but got {V.space}"
                )
        R_XYYX = self.riemann_curvature(X, Y, Y, X)
        denominator = self.g(X, X) * self.g(Y, Y) - self.g(X, Y) ** 2
        xp = namespace(denominator)
        denominator = xp.where(denominator == 0, xp.finfo(denominator.dtype).eps, denominator)
        return R_XYYX / denominator

    # -------------------------------------------------------------------------
    # Curvature of the immersion
    # -------------------------------------------------------------------------

    def tangent_frame(self, d: int) -> np.ndarray:
        """
        Orthonormal basis e_1, ..., e_d of the estimated tangent space at each point.

        On a d-dimensional manifold the matrix Γ(x_i, x_j) projects onto the tangent
        space, so its d leading eigenvectors span it.

        Parameters
        ----------
        d : int
            Dimension of the manifold.

        Returns
        -------
        frame : np.ndarray
            Eigenvectors in the immersion coordinates, one per column.
            Shape: [n, dim, d]
        """
        return self._leading_eigenspace(d)[1]

    def _leading_eigenspace(self, d):
        """The d largest eigenvalues [n, d] and eigenvectors [n, dim, d] of Γ(x_i, x_j)."""
        if not 1 <= d <= self.dim:
            raise ValueError(f"The dimension must be between 1 and {self.dim}, but got {d}.")
        gamma = self.cache.gamma_coords
        eigenvalues, vectors = namespace(gamma).linalg.eigh(gamma)
        return eigenvalues[:, -d:], vectors[:, :, -d:]

    def second_fundamental_form(self, d: int) -> np.ndarray:
        """
        Second fundamental form α(e_i, e_j), the normal part of the Hessian of x.

        By the Gauss equation it determines the Riemann curvature,
        R(X, Y, Z, W) = ⟨α(Y, Z), α(X, W)⟩ - ⟨α(X, Z), α(Y, W)⟩.

        Parameters
        ----------
        d : int
            Dimension of the manifold.

        Returns
        -------
        alpha : np.ndarray
            Normal vectors α(e_i, e_j), where e_i are the columns of tangent_frame(d).
            Shape: [n, d, d, dim]
        """
        eigenvalues, frame = self._leading_eigenspace(d)
        hessian = contract("pabk,pai,pbj->pijk", self.cache.hessian_coords, frame, frame)
        tangential = contract("pijk,pkl,pml->pijm", hessian, frame, frame)
        # Diffusion finds Γ up to a constant. The leading eigenvalues should average
        # to one, and the Hessian is quadratic in Γ.
        scale = namespace(eigenvalues).quantile(eigenvalues.mean(1), 0.5)
        return (hessian - tangential) / scale**2

    def scalar_curvature(self, d: int) -> np.ndarray:
        """
        Scalar curvature by the Gauss equation, regularised.

        S = ∑_ij R(e_i, e_j, e_j, e_i) = |∑_i α(e_i, e_i)|² - ∑_ij |α(e_i, e_j)|²

        On a surface this is twice the Gaussian curvature. It takes one derivative
        less than sectional_curvature and is more accurate on random samples, but
        the immersion must be isometric.

        Parameters
        ----------
        d : int
            Dimension of the manifold.

        Returns
        -------
        S : np.ndarray
            Scalar curvature at each data point.
            Shape: [n]
        """
        alpha = self.second_fundamental_form(d)
        trace = contract("piia->pa", alpha)
        return self._regularise((trace**2).sum(1) - (alpha**2).sum((1, 2, 3)))

    # -------------------------------------------------------------------------
    # Factory methods to create functions, vector fields, forms, and tensors
    # from data basis values.
    # -------------------------------------------------------------------------

    def function(self, f_data):
        """
        Create a Function object from pointwise values.

        Parameters
        ----------
        f_data : np.ndarray
            Function values at each data point.
            Shape: [..., n]

        Returns
        -------
        f : Function
            Function object expanded in the basis {φ_i}.
        """
        return tensors.Function.from_pointwise_basis(f_data, self)

    def vector_field(self, X_data, mode="pullback"):
        """
        Create a VectorField object from data basis values.

        Parameters
        ----------
        X_data : np.ndarray, shape (..., n, dim)
            Vector field values at each data point, optionally batched over leading axes.
        mode : str, optional (default="pullback")
            Mode of conversion:
            - "pullback": uses the pullback operation to convert to diffusion basis.
            - "reconstruct": uses least-squares reconstruction to convert to diffusion basis.

        Returns
        -------
        X : VectorField
            VectorField object with diffusion basis coefficients.
        """
        X_data = asarray(X_data, self.function_basis)
        if X_data.ndim < 2 or X_data.shape[-2:] != (self.n, self.dim):
            raise ValueError(
                "Vector field data must have trailing shape "
                f"({self.n}, {self.dim}), got {X_data.shape}"
            )
        if mode == "pullback":
            return tensors.VectorField.from_pointwise_basis(X_data, self)
        elif mode == "reconstruct":
            return tensors.VectorField.from_reconstruction(X_data, self)
        else:
            raise ValueError('Mode must be either "pullback" or "reconstruct".')

    def form(self, form_data, degree):
        """
        Create a Form object from data basis values.

        Parameters
        ----------
        form_data : np.ndarray, shape (..., n, C(d,k))
            Form values at each data point, optionally batched over leading axes.
            When ``degree`` is 0, this argument is interpreted as function values
            and a :class:`Function` is returned instead.
        degree : int
            Degree k of the differential form. Must be at least 0.

        Returns
        -------
        form : Form
            Form object with diffusion basis coefficients.
        """
        if degree == 0:
            return self.function(form_data)

        form_data = asarray(form_data, self.function_basis)
        return tensors.Form.from_pointwise_basis(form_data, self, degree)

    def tensor02(self, tensor_data):
        """Create a Tensor02 object from data basis values."""

        tensor_data = asarray(tensor_data, self.function_basis)
        return tensors.Tensor02.from_pointwise_basis(tensor_data, self)

    def tensor02sym(self, tensor_data):
        """Create a symmetric (0,2)-tensor object from data basis values."""

        tensor_data = asarray(tensor_data, self.function_basis)
        return tensors.Tensor02Sym.from_pointwise_basis(tensor_data, self)

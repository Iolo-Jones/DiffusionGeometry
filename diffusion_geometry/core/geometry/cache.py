from functools import cached_property, wraps
from inspect import signature

import numpy as np

from diffusion_geometry import operators
from diffusion_geometry._array import namespace
from diffusion_geometry.core import ImmersedMarkovTriple, compound_matrix

from .geometry_engine import GeometryEngine


def cache_by_degree(method):
    """
    Cache a method of one argument (the degree) on its instance.

    Unlike lru_cache, the cache is stored on the instance, so it is freed
    together with the geometry. form_space(1) and form_space(degree=1)
    share one entry.
    """
    parameters = signature(method)

    @wraps(method)
    def cached(self, *args, **kwargs):
        (degree,) = parameters.bind(self, *args, **kwargs).args[1:]
        cache = self.__dict__.setdefault("_cache_by_degree", {})
        key = (method.__name__, degree)
        if key not in cache:
            cache[key] = method(self, degree)
        return cache[key]

    return cached


class DiffusionGeometryCache(GeometryEngine):
    """
    Cache engine for computing and caching Diffusion Geometry tensors,
    at all n points or only at the given rows.
    """

    def __init__(self, data: ImmersedMarkovTriple, xp=None, rows=None):
        super().__init__(xp=namespace(data.function_basis) if xp is None else xp)
        self.triple = data
        self.rows = rows

    def at(self, rows) -> "DiffusionGeometryCache":
        """The same fields at some of the points, computed on demand."""
        return DiffusionGeometryCache(self.triple, self.xp, rows)

    @property
    def measure(self) -> np.ndarray:
        """Masses μ of the points. Shape: [rows]"""
        return self.triple.measure if self.rows is None else self.triple.measure[self.rows]

    @property
    def function_basis(self) -> np.ndarray:
        """Values φ_i of the coefficient functions. Shape: [rows, n_function_basis]"""
        basis = self.triple.function_basis
        return basis if self.rows is None else basis[self.rows]

    @cached_property
    def gamma_functions(self) -> np.ndarray:
        """
        Compute the carré du champ tensor of the basis of coefficient functions.
        Γ(φ_i, φ_j) for i,j ≤ n_function_basis.

        Returns
        -------
        CdC : np.ndarray
            Carré du champ tensor. Shape: [n, n_function_basis, n_function_basis]
        """
        u = self.triple.function_basis
        return self.triple.cdc(u, u, self.rows)

    @cache_by_degree
    def gamma_coefficients(self, n_coefficients: int) -> np.ndarray:
        """
        Γ(φ_i, φ_j) for i,j ≤ n_coefficients. Smaller than gamma_functions
        when the forms use fewer functions than the function space.
        """
        if n_coefficients == self.triple.n_function_basis:
            return self.gamma_functions
        u = self.triple.function_basis[:, :n_coefficients]
        return self.triple.cdc(u, u, self.rows)

    @cached_property
    def gamma_coords(self) -> np.ndarray:
        """
        Carré du champ tensor of the immersion coordinates.
        Γ(x_i, x_j)

        Returns
        -------
        CdC : np.ndarray
            Carré du champ tensor. Shape: [n, dim, dim]
        """
        x = self.triple.immersion_coords
        return self.triple.cdc(x, x, self.rows)

    @cached_property
    def gamma_coords_regularised(self) -> np.ndarray:
        """
        Compute the regularised carré du champ tensor of immersion_coords functions.
        Gamma(x_i, x_j)

        WARNING: this will lose positive semi-definiteness and so should not be used
        as a metric! Only for passing to an iterated carré du champ computation.

        Returns:
        --------
        CdC: np.ndarray (n, dim, dim)
            Carré du champ tensor of the data.
        """
        return self.triple.regularise(self.gamma_coords)

    @cached_property
    def gamma_mixed(self) -> np.ndarray:
        """
        Carré du champ tensor of the immersion coordinates and coefficient functions.
        Γ(x_i, φ_j)

        Returns
        -------
        CdC : np.ndarray
            Carré du champ tensor. Shape: [n, dim, n_function_basis]
        """
        return self.triple.cdc(
            self.triple.immersion_coords, self.triple.function_basis, self.rows
        )

    @cached_property
    def gamma_ambient(self) -> np.ndarray:
        """
        Carré du champ tensor of immersion_coords functions
        and ambient coordinates.
        Gamma(x_i, x_j)

        Returns:
        --------
        CdC: np.ndarray (n, ambient_dim, dim)
            Carré du champ tensor of the data.
        """
        if self.triple.data_matrix is None:
            return self.gamma_coords
        else:
            return self.triple.cdc(
                self.triple.data_matrix, self.triple.immersion_coords
            )

    @cache_by_degree
    def gamma_coords_compound(self, k: int) -> np.ndarray:
        """
        Compound matrix of gamma_coords, the determinants det(Γ(x_J, x_{J'})).
        Shape: [n, Ck, Ck] where Ck = comb(d, k)
        """
        assert (
            1 <= k <= self.triple.dim
        ), f"Form degree k={k} must be between 1 and {self.triple.dim}"

        # The 1st compound is the matrix itself.
        if k == 1:
            return self.gamma_coords

        return compound_matrix(self.gamma_coords, k)

    @cached_property
    def hessian_functions(self) -> np.ndarray:
        """
        Hessian matrix tensor H(phi_k)(x_i, x_j).
        Regularised.
        """
        hess = operators.hessian_functions(
            self.triple.function_basis,
            self.triple.immersion_coords,
            self.gamma_coords_regularised,
            # this is the only use of gamma_mixed_regularised so we do not cache it
            self.triple.regularise(self.gamma_mixed),
            cdc=self.triple.cdc,
        )
        return self.triple.regularise(hess)

    @cached_property
    def hessian_coords(self) -> np.ndarray:
        """
        Hessian of the coordinates H(x_k)(x_i, x_j).
        Regularised.
        """
        hess = operators.hessian_coords(
            self.triple.immersion_coords,
            self.gamma_coords_regularised,
            cdc=self.triple.cdc,
        )
        return self.triple.regularise(hess)

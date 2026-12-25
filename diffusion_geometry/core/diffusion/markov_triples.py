"""Markov triples (M, μ, Γ), which hold all the data that diffusion geometry needs."""

from typing import Callable, Optional

import numpy as np


class MarkovTriple:
    """
    A Markov triple (M, μ, Γ) on n sample points.

    Parameters
    ----------
    function_basis : array
        Values of the trial functions φ_i, one per column.
        Shape: [n, n0]
    measure : array
        Integration weights μ of the points.
        Shape: [n]
    carre_du_champ : callable
        Γ(f, h) for arrays f and h with the points on their first axis. It pairs
        every component of f with every component of h. An optional argument
        rows restricts the output to those points, for integrals over many points.
    regularise : callable, optional
        Smooths an array of pointwise values, and keeps its shape.
    """

    def __init__(
        self,
        function_basis: np.ndarray,
        measure: np.ndarray,
        carre_du_champ: Callable[[np.ndarray, np.ndarray], np.ndarray],
        regularise: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ):
        self.function_basis = function_basis
        self.measure = measure
        self._cdc = carre_du_champ
        self._regularise = regularise
        self.n, self.n_function_basis = function_basis.shape

    def cdc(self, f: np.ndarray, h: np.ndarray, rows=None) -> np.ndarray:
        """
        Evaluate the carré du champ Γ(f, h).

        Parameters
        ----------
        f, h : array
            Shapes: [n, *F] and [n, *H]
        rows : array, optional
            Indices of the points at which to evaluate Γ, by default all.

        Returns
        -------
        gamma : array
            Shape: [rows, *F, *H]
        """
        return self._cdc(f, h) if rows is None else self._cdc(f, h, rows=rows)

    def regularise(self, x: np.ndarray) -> np.ndarray:
        """Smooth pointwise values x, or return them unchanged without a regulariser."""
        return x if self._regularise is None else self._regularise(x)


class ImmersedMarkovTriple(MarkovTriple):
    """
    A Markov triple with coordinates x : M → ℝᵈ.

    The differentials dx_j of the coordinates generate the tensors on M as
    modules over the functions.

    Parameters
    ----------
    function_basis, measure, carre_du_champ, regularise
        As in MarkovTriple.
    immersion_coords : array
        Coordinates x of the points.
        Shape: [n, d]
    data_matrix : array, optional
        Original data at the same points, with any number of features.
        Shape: [n, p]
    energy : callable, optional
        Direct computation of ∫ Γ(φ_i, φ_j) dμ from the basis and the measure.
    """

    def __init__(
        self,
        function_basis: np.ndarray,
        measure: np.ndarray,
        carre_du_champ: Callable[[np.ndarray, np.ndarray], np.ndarray],
        immersion_coords: np.ndarray,
        data_matrix: Optional[np.ndarray] = None,
        regularise: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        energy: Optional[Callable] = None,
    ):
        super().__init__(function_basis, measure, carre_du_champ, regularise)
        self.immersion_coords = immersion_coords
        self.data_matrix = data_matrix
        self.energy = energy
        self.dim = immersion_coords.shape[1]

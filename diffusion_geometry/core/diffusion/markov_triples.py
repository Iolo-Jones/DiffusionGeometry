from typing import Callable, Optional

import numpy as np

from .tangent import TangentialCarreDuChamp


class MarkovTriple:
    """
    Data container for a Markov triple (M, μ, Γ) in coefficient form.

    This object stores:
    - coefficient functions {φ_i} sampled at n points,
    - a discrete measure μ on those points,
    - a carré du champ callback Γ(f, h) acting on pointwise function values.

    Shape notation:
    - n: number of sampled points.
    - n0: number of basis functions (n_function_basis).
    """

    def __init__(
        self,
        function_basis: np.ndarray,
        measure: np.ndarray,
        carre_du_champ: Callable[[np.ndarray, np.ndarray], np.ndarray],
        regularise: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ):
        """
        Initialise a Markov triple.

        Args:
            function_basis: Array of shape (n, n0) with columns equal to
                coefficient functions φ_i evaluated at sample points.
            measure: Array of shape (n,) containing pointwise integration
                weights / stationary measure values.
            carre_du_champ: Callable implementing Γ(f, h) for arrays f
                and h with leading point axis n. Pairs every component of f
                with each component of h.
            regularise: Optional callable that maps an input array to a
                regularised array of the same shape.
        """
        self.function_basis = function_basis
        self.measure = measure
        self._cdc = carre_du_champ
        self._regularise = regularise
        self.n, self.n_function_basis = function_basis.shape

    def cdc(self, f: np.ndarray, h: np.ndarray) -> np.ndarray:
        """
        Evaluate the carré du champ Γ(f, h).

        Args:
            f: Array with leading shape (n, ...).
            h: Array with leading shape (n, ...).

        Returns:
            For shapes (n, *F) and (n, *H), the result has shape (n, *F, *H).
        """
        return self._cdc(f, h)

    def regularise(self, x: np.ndarray) -> np.ndarray:
        """
        Apply the optional regularisation map.

        Args:
            x: Input array of arbitrary shape.

        Returns:
            If no regulariser is set, returns x unchanged. Otherwise returns
            regularise(x), typically with the same shape as x.
        """
        if self._regularise is None:
            return x
        return self._regularise(x)


class ImmersedMarkovTriple(MarkovTriple):
    """
    Markov triple with an immersion into Euclidean ambient coordinates.

    In addition to :class:`MarkovTriple`, this class stores coordinates
    x : M → R^d. These immersion coordinates are required to generate the
    tensor algebra as an A-module via coordinate differentials and their
    tensor products over the function algebra A.

    Shape notation:
    - n: number of sampled points.
    - n0: number of function basis elements.
    - d: ambient coordinate dimension.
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
        """
        Initialise an immersed Markov triple.

        Args:
            function_basis: Array of shape (n, n0).
            measure: Array of shape (n,).
            carre_du_champ: Carré du champ callable as in :class:`MarkovTriple`.
            immersion_coords: Ambient coordinates of shape (n, d) used as
                the immersion / embedding; required to generate the tensor
                algebra as an A-module.
            energy: Optional direct computation of ∫ Γ(φᵢ, φⱼ) dμ from basis and measure.
            data_matrix: Optional raw data matrix associated with the same
                points, typically shape (n, p) for some feature dimension p.
            regularise: Optional regularisation callable passed to the base class.
        """
        super().__init__(
            function_basis=function_basis,
            measure=measure,
            carre_du_champ=carre_du_champ,
            regularise=regularise,
        )
        self.immersion_coords = immersion_coords
        self.data_matrix = data_matrix
        self.energy = energy
        self.dim = self.immersion_coords.shape[1]

    def tangential(self, d: int) -> "ImmersedMarkovTriple":
        """The same triple with Γ replaced by :class:`TangentialCarreDuChamp`."""
        cdc = TangentialCarreDuChamp(self._cdc, self.immersion_coords, d)
        return ImmersedMarkovTriple(
            function_basis=self.function_basis,
            measure=self.measure,
            carre_du_champ=cdc,
            immersion_coords=self.immersion_coords,
            data_matrix=self.data_matrix,
            regularise=self._regularise,
            energy=cdc.energy,
        )

"""Direct sums of tensor spaces and their elements."""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Sequence

import numpy as np
from scipy import linalg

from diffusion_geometry._array import is_torch, namespace

from .space import BaseTensorSpace
from .tensor import Tensor

if TYPE_CHECKING:
    from diffusion_geometry.core import DiffusionGeometry


class DirectSumElement(Tensor):
    """
    Tensor living in a direct sum of tensor spaces.

    Stores coefficients for multiple tensor types concatenated along the last axis.
    Use `unpack()` to extract individual tensor components.
    """

    def unpack(self) -> tuple[Tensor, ...]:
        """The components of this element, one tensor for each summand space."""
        parts = self.space.split_coeffs(self.coeffs)
        return tuple(space.wrap(part) for space, part in zip(self.space.spaces, parts))

    def to_pointwise_basis(self) -> np.ndarray:
        """Not implemented for direct sum elements."""
        raise NotImplementedError(
            "Convert each component to the pointwise basis individually after unpack()."
        )


class DirectSumSpace(BaseTensorSpace):
    """
    Direct sum of tensor spaces sharing a :class:`DiffusionGeometry`.

    Combines multiple tensor spaces into a single space whose elements
    are tuples of elements from the constituent spaces. Coefficients
    are concatenated along the last axis.
    """

    element = DirectSumElement

    # -------------------------------------------------------------------------
    # Construction
    # -------------------------------------------------------------------------

    def __init__(
        self, dg: "DiffusionGeometry", spaces: Sequence[BaseTensorSpace]
    ) -> None:
        assert spaces, "Direct sum requires at least one space"
        super().__init__(dg)
        flattened: list[BaseTensorSpace] = []
        for space in spaces:
            assert (
                space.dg == dg
            ), "All summands in a direct sum must share the same DiffusionGeometry"
            if isinstance(space, DirectSumSpace):
                flattened.extend(space.spaces)
            else:
                flattened.append(space)
        self._spaces = tuple(flattened)

    @property
    def spaces(self) -> tuple[BaseTensorSpace, ...]:
        """Underlying tensor spaces that form the direct sum."""
        return self._spaces

    @cached_property
    def dim(self) -> int:
        """Dimension of the coefficient space is the sum of the dimensions of the constituent spaces."""
        return sum(space.dim for space in self._spaces)

    @cached_property
    def _coeff_slices(self) -> tuple[slice, ...]:
        """Slices for splitting the coefficient vector into constituent spaces."""
        slices: list[slice] = []
        offset = 0
        for space in self._spaces:
            size = space.dim
            slices.append(slice(offset, offset + size))
            offset += size
        return tuple(slices)

    # -------------------------------------------------------------------------
    # Metric and Gram matrix
    # -------------------------------------------------------------------------

    def _block_diag(self, name: str) -> np.ndarray:
        """Block-diagonal matrix with the named matrix of each summand as a block."""
        blocks = [getattr(space, name) for space in self._spaces]
        library = namespace(blocks[0]) if is_torch(blocks[0]) else linalg
        return library.block_diag(*blocks)

    @cached_property
    def gram(self) -> np.ndarray:
        """
        Block-diagonal Gram matrix, where each block is the Gram matrix of a summand space.
        """
        return self._block_diag("gram")

    @cached_property
    def gram_inv(self) -> np.ndarray:
        """Pseudoinverse of the block-diagonal Gram matrix."""
        return self._block_diag("gram_inv")

    @cached_property
    def orthonormal_basis(self) -> np.ndarray:
        """The combined orthonormal basis for the direct sum space."""
        return self._block_diag("orthonormal_basis")

    def metric_apply(self, a_coeffs: np.ndarray, b_coeffs: np.ndarray) -> np.ndarray:
        """
        Apply the metric to two direct sum elements by summing the metric contributions
        from each individual tensor component.
        """
        parts = zip(self._spaces, self.split_coeffs(a_coeffs), self.split_coeffs(b_coeffs))
        return sum(space.metric_apply(a, b) for space, a, b in parts)

    # -------------------------------------------------------------------------
    # Packing
    # -------------------------------------------------------------------------

    def pack(self, *tensors) -> "DirectSumElement":
        """Combine one tensor for each summand, with equal batch shapes, into an element."""
        assert len(tensors) == len(
            self._spaces
        ), f"Expected {len(self._spaces)} tensors, received {len(tensors)}"
        parts = [tensor.coeffs for tensor in tensors]
        assert all(
            part.shape[:-1] == parts[0].shape[:-1] for part in parts
        ), "Tensors must share the same batch shape"
        return self.wrap(namespace(parts[0]).concatenate(parts, axis=-1))

    def split_coeffs(self, coeffs: np.ndarray) -> tuple[np.ndarray, ...]:
        """Split coefficients of the direct sum into those of each summand."""
        return tuple(coeffs[..., sl] for sl in self._coeff_slices)

    # -------------------------------------------------------------------------
    # Equality and hashing
    # -------------------------------------------------------------------------

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, DirectSumSpace):
            return False
        if self.dg != other.dg:
            return False
        if len(self._spaces) != len(other._spaces):
            return False
        return all(a == b for a, b in zip(self._spaces, other._spaces))

    def __hash__(self) -> int:
        return hash((DirectSumSpace, self.dg, self._spaces))

    def __repr__(self) -> str:
        parts = ", ".join(space.__class__.__name__ for space in self._spaces)
        return f"DirectSumSpace(spaces=[{parts}], dim={self.dim})"

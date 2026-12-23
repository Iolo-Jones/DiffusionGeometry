"""
Direct sum element tensor for diffusion geometry.

Represents an element in the direct sum of multiple tensor spaces.
"""

from __future__ import annotations

import numpy as np

from diffusion_geometry.tensors.base_tensor.base_tensor import Tensor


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

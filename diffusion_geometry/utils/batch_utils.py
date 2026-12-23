"""
Utility functions for batch handling.
"""

from __future__ import annotations

import numpy as np


def compatible_batches(shape1: tuple[int, ...], shape2: tuple[int, ...]) -> bool:
    """
    Check if two batch shapes are broadcast-compatible.

    Parameters
    ----------
    shape1 : tuple of int
        First batch shape.
    shape2 : tuple of int
        Second batch shape.

    Returns
    -------
    bool
        True if shapes can be broadcast together.
    """
    try:
        np.broadcast_shapes(shape1, shape2)
        return True
    except ValueError:
        return False

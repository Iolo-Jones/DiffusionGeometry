import numpy as np


def validate_indices(indices, n_source, n_target):
    """
    Check a map from n_source points to n_target points, given by one
    target index per source point, and return it as a read-only array.
    """
    indices = np.array(indices)
    if indices.shape != (n_source,):
        raise ValueError("Expected one target index per source point.")
    if indices.dtype.kind not in "iu":
        raise TypeError("Indices must be integers.")
    if np.any(indices < 0) or np.any(indices >= n_target):
        raise ValueError("Target index out of bounds.")
    indices = indices.astype(np.intp)
    indices.flags.writeable = False
    return indices

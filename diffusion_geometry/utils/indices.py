import numpy as np


def validate_indices(indices, n_source, n_target):
    """Copy a map from n_source points to indices 0, …, n_target − 1."""
    array = np.asarray(indices)
    if array.shape != (n_source,):
        raise ValueError("Expected one target index per source point.")
    # NumPy silently converts a mixed list of booleans and integers to integers.
    if array.dtype.kind not in "iu" or (
        not isinstance(indices, np.ndarray)
        and any(isinstance(i, (bool, np.bool_)) for i in indices)
    ):
        raise TypeError("Indices must be integers, excluding booleans.")
    if np.any(array < 0) or np.any(array >= n_target):
        raise ValueError("Target index out of bounds.")

    result = array.astype(np.intp, copy=True)
    result.flags.writeable = False
    return result

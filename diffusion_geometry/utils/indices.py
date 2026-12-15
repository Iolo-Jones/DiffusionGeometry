import numpy as np

from diffusion_geometry._array import indices as device_indices, is_torch


def validate_indices(indices, n_source, n_target, like=None):
    """
    Check a map from n_source points to n_target points, given by one
    target index per source point. Returns a copy, on the device of `like`
    for torch tensors and read-only for NumPy.
    """
    if is_torch(like):
        indices = device_indices(indices, like).clone()
    else:
        indices = np.array(indices)
        if indices.dtype.kind not in "iu":
            raise TypeError("Indices must be integers.")
    if indices.shape != (n_source,):
        raise ValueError("Expected one target index per source point.")
    if ((indices < 0) | (indices >= n_target)).any():
        raise ValueError("Target index out of bounds.")
    if not is_torch(indices):
        indices = indices.astype(np.intp)
        indices.flags.writeable = False
    return indices

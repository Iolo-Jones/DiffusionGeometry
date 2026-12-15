"""Small differences between NumPy and torch. Import torch only for tensor inputs."""

import sys

import numpy as np


def is_torch(x):
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(x, torch.Tensor)


def namespace(x):
    return sys.modules["torch"] if is_torch(x) else np


def asarray(x, like=None):
    """Keep autograd history and place external values beside the reference."""
    if is_torch(like):
        import torch

        complex_input = x.is_complex() if is_torch(x) else np.iscomplexobj(x)
        if complex_input and not like.is_complex():
            return torch.as_tensor(x, device=like.device)
        return torch.as_tensor(x, device=like.device, dtype=like.dtype)
    if is_torch(x):
        if like is not None:
            raise TypeError("Construct the geometry with torch tensors first.")
        return x
    return np.asarray(x)


def indices(x, like):
    """Move integer lookup tables to the data device."""
    if is_torch(like):
        import torch

        if isinstance(x, np.ndarray) and not x.flags.writeable:
            x = x.copy()
        result = torch.as_tensor(x, device=like.device)
        if result.numel() and result.dtype not in (torch.int32, torch.int64):
            raise TypeError("Expected integer indices.")
        return result.long()
    return np.asarray(x)


def eye(n, like):
    if is_torch(like):
        return namespace(like).eye(n, device=like.device, dtype=like.dtype)
    return np.eye(n, dtype=like.dtype)


def sqrt_nonnegative(x):
    if is_torch(x):
        return x.clamp_min(0).sqrt()
    return np.sqrt(np.maximum(x, 0))


def promote_for_signal(matrix, signal):
    """Torch matrix products require matching real or complex dtypes."""
    if is_torch(signal) and signal.is_complex():
        return matrix.to(signal.dtype)
    return matrix


def index_sum(values, index, n):
    """Sum the rows of values into n rows: out[i] = Σ values[e] over index[e] = i."""
    if is_torch(values):
        return values.new_zeros((n,) + values.shape[1:]).index_add(0, index, values)
    out = np.zeros((n,) + values.shape[1:], dtype=values.dtype)
    np.add.at(out, index, values)
    return out

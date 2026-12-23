from functools import lru_cache
from itertools import combinations, combinations_with_replacement, permutations

import numpy as np
from opt_einsum import contract
from scipy.special import comb

from diffusion_geometry._array import asarray, indices, zeros


@lru_cache(maxsize=None)
def get_symmetric_basis_indices(d):
    """
    Returns the multi-indices for the symmetric (0,2)-tensor basis.

    Parameters
    ----------
    d : int
        Dimension of the underlying space.

    Returns
    -------
    idx : int array
        Array of multi-indices.
        Shape: [d * (d + 1) / 2, 2]
    """
    idx = np.array(list(combinations_with_replacement(range(d), 2)), dtype=int)
    idx.setflags(write=False)  # (C, 2)
    return idx


@lru_cache(maxsize=None)
def get_wedge_basis_indices(d, k):
    """
    Returns the multi-indices for the wedge product basis.

    Parameters
    ----------
    d : int
        Dimension of the underlying space.
    k : int
        Form degree.

    Returns
    -------
    idx : int array
        Array of multi-indices.
        Shape: [comb(d, k), k]
    """
    idx = np.array(list(combinations(range(d), k)), dtype=int)
    idx.setflags(write=False)  # (C, k)
    return idx


@lru_cache(maxsize=None)
def get_wedge_product_indices(d, k1, k2):
    """
    Indices and signs for the wedge product of a k1-form and a k2-form.

    Computes I, J, K such that dx_I ∧ dx_J = sgn * dx_K.

    Parameters
    ----------
    d : int
        Dimension.
    k1 : int
        Degree of first form.
    k2 : int
        Degree of second form.

    Returns
    -------
    target_indices : int array
        Indices of the result form (K).
        Shape: [L]
    left_indices : int array
        Indices of the first factor (I).
        Shape: [L]
    right_indices : int array
        Indices of the second factor (J).
        Shape: [L]
    signs : int8 array
        Parity signs (+1 or -1).
        Shape: [L]

    Where L = comb(d, k1+k2) * comb(k1+k2, k1).
    """
    # Every target K of size k = k1 + k2 splits into I and its complement J in the
    # same comb(k, k1) ways, listed here as positions within K.
    k = k1 + k2
    left = np.array(list(combinations(range(k), k1)))
    chosen = np.zeros((len(left), k), dtype=bool)
    np.put_along_axis(chosen, left, True, axis=1)
    right = np.nonzero(~chosen)[1].reshape(len(left), k2)

    # Sorting (I, J) into K moves each entry of I past the smaller entries of J.
    inversions = left.sum(axis=1) - k1 * (k1 - 1) // 2
    split_signs = np.where(inversions % 2, -1, 1).astype(np.int8)

    K = get_wedge_basis_indices(d, k)
    result = (
        np.repeat(np.arange(len(K)), len(left)),
        lex_rank(K[:, left], d).ravel(),
        lex_rank(K[:, right], d).ravel(),
        np.tile(split_signs, len(K)),
    )
    for array in result:
        array.setflags(write=False)
    return result


@lru_cache(maxsize=None)
def kp1_children_and_signs(d, k):
    """
    The k-dimensional faces J \\ {j_r} of every multi-index J = (j_0 < ... < j_k).

    Expanding a (k+1) × (k+1) determinant along one row leaves the minors
    without column r, with signs (-1)^r.

    Returns
    -------
    idx_k : int array
        Multi-indices of the k-forms.
        Shape: [Ck, k] where Ck = comb(d, k)
    idx_kp1 : int array
        Multi-indices J of the (k+1)-forms.
        Shape: [Ckp1, k + 1]
    children : int array
        Position of J \\ {j_r} in idx_k.
        Shape: [Ckp1, k + 1]
    signs : int array
        Alternating signs (-1)^r.
        Shape: [k + 1]
    """
    assert 1 <= k <= d - 1, f"Form degree k={k} must be between 1 and {d - 1}"
    idx_k, idx_kp1 = get_wedge_basis_indices(d, k), get_wedge_basis_indices(d, k + 1)
    # Combinations omit the last entry first, so reverse them to omit entry r in row r.
    others = np.array(list(combinations(range(k + 1), k)))[::-1]
    children = lex_rank(idx_kp1[:, others], d)
    signs = (-1) ** np.arange(k + 1)
    children.setflags(write=False)
    signs.setflags(write=False)
    return idx_k, idx_kp1, children, signs


def expand_symmetric_tensor_coeffs(coeffs: np.ndarray, d: int) -> np.ndarray:
    """
    Write symmetric (0,2)-tensors in the basis of all (0,2)-tensors.

    Parameters
    ----------
    coeffs : array
        Coefficients of φ_i dx_j dx_k for j ≤ k.
        Shape: [..., n1 * d * (d + 1) / 2]
    d : int
        Dimension of the coordinates.

    Returns
    -------
    array
        Coefficients of φ_i dx_j ⊗ dx_k.
        Shape: [..., n1 * d * d]
    """
    # Both orders of a pair (j, k) read the same coefficient.
    j, k = get_symmetric_basis_indices(d).T
    lookup = np.empty((d, d), dtype=int)
    lookup[j, k] = lookup[k, j] = np.arange(len(j))
    pairs = coeffs.reshape(coeffs.shape[:-1] + (-1, len(j)))
    return pairs[..., indices(lookup.ravel(), coeffs)].reshape(coeffs.shape[:-1] + (-1,))


def symmetrise_tensor_coeffs(coeffs: np.ndarray, d: int) -> np.ndarray:
    """
    Project (0,2)-tensors onto the symmetric subspace.

    Parameters
    ----------
    coeffs : array
        Coefficients of φ_i dx_j ⊗ dx_k.
        Shape: [..., n1 * d * d]
    d : int
        Dimension of the coordinates.

    Returns
    -------
    array
        Coefficients of φ_i dx_j dx_k for j ≤ k.
        Shape: [..., n1 * d * (d + 1) / 2]
    """
    j, k = indices(get_symmetric_basis_indices(d), coeffs).T
    pairs = coeffs.reshape(coeffs.shape[:-1] + (-1, d, d))
    symmetric = (pairs[..., j, k] + pairs[..., k, j]) / 2
    return symmetric.reshape(coeffs.shape[:-1] + (-1,))


def lex_rank(idx, n):
    """
    Position of each k-combination of {0, ..., n-1} in lexicographic order.

    Parameters
    ----------
    idx : int array
        Strictly increasing multi-indices (i_1 < ... < i_k).
        Shape: [..., k]
    n : int
        Size of the ground set.

    Returns
    -------
    ranks : int array
        Shape: [...]
    """
    # Combinations that agree before position r but have a smaller r-th entry i come
    # first. For each i there are comb(n - 1 - i, k - r - 1) ways to continue. Summing
    # these from the previous entry to i_r gives a difference of two binomials.
    previous = np.concatenate((np.full_like(idx[..., :1], -1), idx[..., :-1]), axis=-1)
    remaining = idx.shape[-1] - np.arange(idx.shape[-1])
    smaller = comb(n - 1 - previous, remaining) - comb(n - idx, remaining)
    return smaller.sum(axis=-1).astype(np.int64)


@lru_cache(maxsize=None)
def _signed_permutations(k: int):
    """All permutations of {0, ..., k-1}, of shape [k!, k], and their signs, of shape [k!]."""
    perms = np.array(list(permutations(range(k))))
    first, second = np.triu_indices(k, 1)
    inversions = (perms[:, first] > perms[:, second]).sum(axis=1)
    return perms, np.where(inversions % 2, -1, 1)


def form_to_ambient_polyvector(form) -> np.ndarray:
    """
    Raise all indices of a k-form α with the carré du champ Γ, for k ≥ 1.

    α^{i_1...i_k} = Γ(x_{i_1}, x_{j_1}) ... Γ(x_{i_k}, x_{j_k}) α_{j_1...j_k}

    Parameters
    ----------
    form : Form
        A single k-form.

    Returns
    -------
    array
        Antisymmetric tensor in the ambient coordinates.
        Shape: [n, D, ..., D]
    """
    n, d, k = form.dg.n, form.dg.dim, form.degree
    data = form.to_pointwise_basis().reshape(n, -1)  # [n, Ck]

    # α_{σ(J)} = sgn(σ) α_J for every permutation σ of a multi-index J.
    perms, signs = _signed_permutations(k)
    targets = get_wedge_basis_indices(d, k)[:, perms].reshape(-1, k)
    values = data[:, :, None] * asarray(signs, data)
    tensor = zeros((n,) + (d,) * k, data)
    tensor[(slice(None), *indices(targets.T, data))] = values.reshape(n, -1)

    # Each step raises the last index and moves it to the front.
    for _ in range(k):
        tensor = contract("p...j,pij->pi...", tensor, form.dg.cache.gamma_ambient)
    return tensor

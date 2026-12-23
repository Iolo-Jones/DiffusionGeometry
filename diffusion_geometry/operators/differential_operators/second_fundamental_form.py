from opt_einsum import contract

from diffusion_geometry._array import namespace

# Number of coordinates whose Hessians are held in memory together.
BLOCK = 8


def second_fundamental_form(coords, gamma_coords, frame, cdc, regularise):
    """
    Computes the second fundamental form α(e_i, e_j) in ambient coordinates.

    Its k-th coordinate is the Hessian H(x_k)(e_i, e_j), with the tangential
    part of the resulting vector removed. We compute the Hessians of a few
    coordinates at a time and contract them with the frame, so the memory
    grows like n D² and not like the n D³ of hessian_coords.

    Parameters
    ----------
    coords : array
        Coordinates x_k.
        Shape: [n, D]
    gamma_coords : array
        Regularised coordinate carré du champ Γ(x_i, x_j).
        Shape: [n, D, D]
    frame : array
        Orthonormal tangent vectors e_i, one per column.
        Shape: [n, D, d]
    cdc : callable
        Function to compute carré du champ Γ(f, h).
    regularise : callable
        Regularisation applied to the Hessians.

    Returns
    -------
    alpha : array
        Second fundamental form.
        Shape: [n, d, d, D]
    """
    D = coords.shape[1]

    def hessian(k):
        # H(x_k)(∇x_i, ∇x_j) for a slice k of coordinates, as in hessian_coords
        composed = cdc(coords, gamma_coords[:, :, k])  # Γ(x_i, Γ(x_j, x_k))
        H = composed + composed.swapaxes(1, 2)
        H = 0.5 * (H - contract("pkij->pijk", cdc(coords[:, k], gamma_coords)))
        return contract("pabk,pai,pbj->pijk", regularise(H), frame, frame)

    blocks = [slice(k, k + BLOCK) for k in range(0, D, BLOCK)]
    H = namespace(coords).concatenate([hessian(k) for k in blocks], -1)
    return H - contract("pijk,pka,pla->pijl", H, frame, frame)

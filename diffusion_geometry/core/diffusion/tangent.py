from opt_einsum import contract

from diffusion_geometry._array import namespace


def tangent_frame(gamma_coords, d):
    """
    Estimate a d-dimensional tangent space at every point.

    On a d-dimensional manifold the matrix Γ(x_i, x_j) is a multiple of the
    projection onto the tangent space, so its d leading eigenvectors span it.

    Parameters
    ----------
    gamma_coords : array
        Coordinate carré du champ Γ(x_i, x_j).
        Shape: [n, D, D]
    d : int
        Dimension of the tangent spaces.

    Returns
    -------
    eigenvalues : array
        The d largest eigenvalues, in ascending order.
        Shape: [n, d]
    frame : array
        Orthonormal eigenvectors, one per column.
        Shape: [n, D, d]
    """
    D = gamma_coords.shape[-1]
    if not 1 <= d <= D:
        raise ValueError(f"The tangent dimension must be between 1 and {D}, but got {d}.")
    eigenvalues, vectors = namespace(gamma_coords).linalg.eigh(gamma_coords)
    return eigenvalues[:, D - d:], vectors[:, :, D - d:]


class TangentialCarreDuChamp:
    """
    Carré du champ of the gradients in an estimated tangent space.

    On a sample the leading eigenvalues of Γ(x_i, x_j) differ, and vary from
    point to point. This noise in the metric is felt by its derivatives. Here
    we replace Γ by

    Γ_T(f, h) = ⟨∇f, ∇h⟩,   ∇f = Γ(x, x)⁺ Γ(x, f),

    where the pseudo-inverse keeps the d leading eigenvalues. So ∇f is the
    slope of a least-squares fit of f, and Γ_T(x_i, x_j) is exactly the
    projection onto the tangent space.
    """

    def __init__(self, cdc, coords, d):
        """
        Parameters
        ----------
        cdc : callable
            The carré du champ Γ(f, h) to replace.
        coords : array
            Coordinates x_i.
            Shape: [n, D]
        d : int
            Dimension of the tangent spaces.
        """
        self.cdc = cdc
        self.coords = coords
        eigenvalues, self.frame = tangent_frame(cdc(coords, coords), d)

        # A point whose neighbours span fewer than d directions has no slope in the others.
        xp = namespace(eigenvalues)
        positive = eigenvalues > xp.finfo(eigenvalues.dtype).eps * eigenvalues.max()
        inverse = positive / xp.where(positive, eigenvalues, 1.0)
        self._dual = (self.frame * inverse[:, None, :]).swapaxes(1, 2)  # [n, d, D]

    def gradient(self, f):
        """Components of ∇f in the tangent frame, [n, *F] -> [n, d, prod(F)]."""
        return self._dual @ self.cdc(self.coords, f.reshape(len(f), -1))

    def __call__(self, f, h):
        """Γ_T(f, h) for shapes [n, *F] and [n, *H]. Shape: [n, *F, *H]"""
        grad_f = self.gradient(f)
        grad_h = grad_f if f is h else self.gradient(h)
        return (grad_f.swapaxes(1, 2) @ grad_h).reshape(f.shape + h.shape[1:])

    def energy(self, basis, measure):
        """∫ Γ_T(φ_i, φ_j) dμ, without storing the integrand."""
        grad = self.gradient(basis)
        return contract("p,pai,paj->ij", measure, grad, grad)

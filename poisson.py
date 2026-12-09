import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


def build_poisson_matrix(Nx, Ny, dx, dy):
    """
    Build the sparse 2D Poisson matrix with homogeneous
    Neumann boundary conditions.

    Pressure correction is stored at cell centres.
    """
    if Nx <= 0 or Ny <= 0:
        raise ValueError("Grid dimensions must be positive.")
    if dx <= 0 or dy <= 0:
        raise ValueError("Grid spacing must be positive.")

    n = Nx * Ny
    A = lil_matrix((n, n))

    for j in range(Ny):
        for i in range(Nx):

            k = j * Nx + i
            diagonal = 0.0

            # Left neighbour
            if i > 0:
                neighbour = k - 1
                coeff = 1.0 / dx**2
                A[k, neighbour] = coeff
                diagonal -= coeff

            # Right neighbour
            if i < Nx - 1:
                neighbour = k + 1
                coeff = 1.0 / dx**2
                A[k, neighbour] = coeff
                diagonal -= coeff

            # Bottom neighbour
            if j > 0:
                neighbour = k - Nx
                coeff = 1.0 / dy**2
                A[k, neighbour] = coeff
                diagonal -= coeff

            # Top neighbour
            if j < Ny - 1:
                neighbour = k + Nx
                coeff = 1.0 / dy**2
                A[k, neighbour] = coeff
                diagonal -= coeff

            A[k, k] = diagonal

    # Fix the pressure correction at the first cell to zero.
    # This removes the arbitrary additive constant.
    A[0, :] = 0.0
    A[:, 0] = 0.0
    A[0, 0] = 1.0

    return A.tocsr()

def solve_poisson(rhs, Nx, Ny, dx, dy):
    """
    Solve the pressure-correction Poisson equation.

    Parameters
    ----------
    rhs : ndarray
        Right-hand side, shape (Ny, Nx).
    """
    if rhs.shape != (Ny, Nx):
        raise ValueError("RHS dimensions do not match the grid.")

    A = build_poisson_matrix(Nx, Ny, dx, dy)

    b = rhs.astype(float).copy().reshape(-1)

    # Reference pressure correction is fixed to zero.
    b[0] = 0.0

    phi = spsolve(A, b)

    return phi.reshape((Ny, Nx))
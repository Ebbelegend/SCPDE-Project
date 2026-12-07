
import numpy as np


def divergence(u, v, dx, dy):
    """
    Calculate the discrete divergence on a MAC grid.

    Parameters
    ----------
    u : ndarray, shape (Ny, Nx+1)
        Horizontal velocity at vertical cell faces.

    v : ndarray, shape (Ny+1, Nx)
        Vertical velocity at horizontal cell faces.

    dx : float
        Horizontal grid spacing.

    dy : float
        Vertical grid spacing.

    Returns
    -------
    div : ndarray, shape (Ny, Nx)
        Discrete divergence at cell centres.
    """

    if dx <= 0 or dy <= 0:
        raise ValueError("Grid spacing must be positive.")

    if u.ndim != 2 or v.ndim != 2:
        raise ValueError("Velocity arrays must be two-dimensional.")

    Ny, Nx_plus_1 = u.shape
    Ny_plus_1, Nx = v.shape

    if Nx_plus_1 != Nx + 1 or Ny_plus_1 != Ny + 1:
        raise ValueError("Incompatible MAC grid dimensions.")

    # Horizontal contribution
    du_dx = (u[:, 1:] - u[:, :-1]) / dx

    # Vertical contribution
    dv_dy = (v[1:, :] - v[:-1, :]) / dy

    # Total discrete divergence
    return du_dx + dv_dy


def pressure_gradient(p, dx, dy):
    """
    Calculate the interior pressure gradient on a MAC grid.

    Returns
    -------
    dp_dx : ndarray, shape (Ny, Nx-1)
        Horizontal pressure gradient.

    dp_dy : ndarray, shape (Ny-1, Nx)
        Vertical pressure gradient.
    """

    if dx <= 0 or dy <= 0:
        raise ValueError("Grid spacing must be positive.")

    if p.ndim != 2:
        raise ValueError("Pressure must be a two-dimensional array.")

    dp_dx = (p[:, 1:] - p[:, :-1]) / dx
    dp_dy = (p[1:, :] - p[:-1, :]) / dy

    return dp_dx, dp_dy

def laplacian(field, dx, dy):
    """
    Calculate the Laplacian at interior points of a 2D field.
    """
    if dx <= 0 or dy <= 0:
        raise ValueError("Grid spacing must be positive.")
    if field.ndim != 2:
        raise ValueError("Field must be a two-dimensional array.")

    d2_dx2 = (
        field[1:-1, 2:]
        - 2 * field[1:-1, 1:-1]
        + field[1:-1, :-2]
    ) / dx**2

    d2_dy2 = (
        field[2:, 1:-1]
        - 2 * field[1:-1, 1:-1]
        + field[:-2, 1:-1]
    ) / dy**2

    return d2_dx2 + d2_dy2

def convection_u(u, v, dx, dy):
    """
    Convective term for horizontal velocity u.
    Evaluated at interior u locations.
    """
    du_dx = (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * dx)
    du_dy = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2 * dy)

    # Interpolate v to u locations
    v_at_u = 0.25 * (
        v[1:-2, :-1] + v[1:-2, 1:]
        + v[2:-1, :-1] + v[2:-1, 1:]
    )

    u_center = u[1:-1, 1:-1]

    return u_center * du_dx + v_at_u * du_dy


def convection_v(u, v, dx, dy):
    """
    Convective term for vertical velocity v.
    Evaluated at interior v locations.
    """
    dv_dx = (v[1:-1, 2:] - v[1:-1, :-2]) / (2 * dx)
    dv_dy = (v[2:, 1:-1] - v[:-2, 1:-1]) / (2 * dy)

    # Interpolate u to v locations
    u_at_v = 0.25 * (
        u[:-1, 1:-2] + u[:-1, 2:-1]
        + u[1:, 1:-2] + u[1:, 2:-1]
    )

    v_center = v[1:-1, 1:-1]

    return u_at_v * dv_dx + v_center * dv_dy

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


def velocity_laplacians(u, v, dx, dy, ghosts):
    """
    Calculate velocity Laplacians at all interior MAC velocity locations.

    ghosts contains:
        u_bottom, u_top, v_left, v_right
    """
    if dx <= 0 or dy <= 0:
        raise ValueError("Grid spacing must be positive.")

    u_bottom, u_top, v_left, v_right = ghosts

    # Extend u with ghost rows at the bottom and top
    u_ext = np.zeros((u.shape[0] + 2, u.shape[1]))
    u_ext[1:-1, :] = u
    u_ext[0, :] = u_bottom
    u_ext[-1, :] = u_top

    # Laplacian of u at all interior horizontal velocity faces
    lap_u = (
        (u[:, 2:] - 2 * u[:, 1:-1] + u[:, :-2]) / dx**2
        + (u_ext[2:, 1:-1] - 2 * u[:, 1:-1]
           + u_ext[:-2, 1:-1]) / dy**2
    )

    # Extend v with ghost columns at the left and right
    v_ext = np.zeros((v.shape[0], v.shape[1] + 2))
    v_ext[:, 1:-1] = v
    v_ext[:, 0] = v_left
    v_ext[:, -1] = v_right

    # Laplacian of v at all interior vertical velocity faces
    lap_v = (
        (v[2:, :] - 2 * v[1:-1, :] + v[:-2, :]) / dy**2
        + (v_ext[1:-1, 2:] - 2 * v_ext[1:-1, 1:-1]
           + v_ext[1:-1, :-2]) / dx**2
    )

    return lap_u, lap_v


def convection_terms(u, v, dx, dy, ghosts):
    """
    Calculate convective terms at all interior MAC velocity locations.

    Uses central differences and four-point interpolation.
    """
    if dx <= 0 or dy <= 0:
        raise ValueError("Grid spacing must be positive.")

    u_bottom, u_top, v_left, v_right = ghosts

    # Extend u with bottom and top ghost rows
    u_ext = np.zeros((u.shape[0] + 2, u.shape[1]))
    u_ext[1:-1, :] = u
    u_ext[0, :] = u_bottom
    u_ext[-1, :] = u_top

    # Extend v with left and right ghost columns
    v_ext = np.zeros((v.shape[0], v.shape[1] + 2))
    v_ext[:, 1:-1] = v
    v_ext[:, 0] = v_left
    v_ext[:, -1] = v_right

    # Horizontal velocity convection
    du_dx = (u[:, 2:] - u[:, :-2]) / (2 * dx)
    du_dy = (u_ext[2:, 1:-1] - u_ext[:-2, 1:-1]) / (2 * dy)

    v_at_u = 0.25 * (
        v[:-1, :-1] + v[:-1, 1:]
        + v[1:, :-1] + v[1:, 1:]
    )

    conv_u = u[:, 1:-1] * du_dx + v_at_u * du_dy

    # Vertical velocity convection
    dv_dx = (v_ext[1:-1, 2:] - v_ext[1:-1, :-2]) / (2 * dx)
    dv_dy = (v[2:, :] - v[:-2, :]) / (2 * dy)

    u_at_v = 0.25 * (
        u[:-1, :-1] + u[:-1, 1:]
        + u[1:, :-1] + u[1:, 1:]
    )

    conv_v = u_at_v * dv_dx + v[1:-1, :] * dv_dy

    return conv_u, conv_v

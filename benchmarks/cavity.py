import numpy as np
from operators import (
    pressure_gradient,
    velocity_laplacians,
    convection_terms
)


def apply_cavity_boundary_conditions(u, v, lid_velocity=1.0):
    """
    Apply lid-driven cavity boundary conditions on a MAC grid.

    u: horizontal velocity, shape (Ny, Nx+1)
    v: vertical velocity, shape (Ny+1, Nx)

    Returns ghost values for tangential wall velocities.
    """

    # Normal velocity: zero at all four walls
    u[:, 0] = 0.0
    u[:, -1] = 0.0

    v[0, :] = 0.0
    v[-1, :] = 0.0

    # Tangential horizontal velocity ghost values
    u_bottom_ghost = -u[0, :]
    u_top_ghost = 2.0 * lid_velocity - u[-1, :]

    # Tangential vertical velocity ghost values
    v_left_ghost = -v[:, 0]
    v_right_ghost = -v[:, -1]

    return (
        u_bottom_ghost,
        u_top_ghost,
        v_left_ghost,
        v_right_ghost
    )
def cavity_laplacians(u, v, dx, dy, ghosts):
    """Calculate cavity velocity Laplacians using shared MAC operators."""
    return velocity_laplacians(u, v, dx, dy, ghosts)


def cavity_convection(u, v, dx, dy, ghosts):
    """Calculate cavity convection using shared MAC operators."""
    return convection_terms(u, v, dx, dy, ghosts)


def cavity_predict_velocity(
    u, v, p, nu, dt, dx, dy,
    lid_velocity=1.0,
    rho=1.0
):
    """
    Compute intermediate MAC-grid velocities, including
    convection, pressure and diffusion contributions.
    """

    # Apply boundary conditions and obtain ghost values
    ghosts = apply_cavity_boundary_conditions(
        u, v, lid_velocity
    )

    # Calculate convection and diffusion
    conv_u, conv_v = cavity_convection(
        u, v, dx, dy, ghosts
    )

    lap_u, lap_v = cavity_laplacians(
        u, v, dx, dy, ghosts
    )

    # Calculate pressure gradient
    grad_p_x, grad_p_y = pressure_gradient(
        p, dx, dy
    )

    # Copy current velocities
    u_star = u.copy()
    v_star = v.copy()

    # Update horizontal velocity
    u_star[:, 1:-1] += dt * (
        -conv_u
        - grad_p_x / rho
        + nu * lap_u
    )

    # Update vertical velocity
    v_star[1:-1, :] += dt * (
        -conv_v
        - grad_p_y / rho
        + nu * lap_v
    )

    # Reapply normal velocity boundary conditions
    apply_cavity_boundary_conditions(
        u_star, v_star, lid_velocity
    )

    return u_star, v_star

def cavity_project_velocity(u_star, v_star, dt, dx, dy):
    """
    Project intermediate velocities onto a divergence-free field.
    """

    from operators import divergence, pressure_gradient
    from poisson import solve_poisson

    Ny, Nx_plus_1 = u_star.shape
    Nx = Nx_plus_1 - 1
    Ny_cells = Ny

    # Calculate divergence before projection
    div_before = divergence(u_star, v_star, dx, dy)

    # Solve pressure-correction Poisson equation
    rhs = div_before / dt

    phi = solve_poisson(rhs, Nx, Ny_cells, dx, dy)

    # Calculate pressure-correction gradient
    grad_phi_x, grad_phi_y = pressure_gradient(phi, dx, dy)

    # Correct velocities
    u_new = u_star.copy()
    v_new = v_star.copy()

    u_new[:, 1:-1] -= dt * grad_phi_x
    v_new[1:-1, :] -= dt * grad_phi_y

    # Calculate divergence after projection
    div_after = divergence(u_new, v_new, dx, dy)

    return u_new, v_new, phi, div_before, div_after


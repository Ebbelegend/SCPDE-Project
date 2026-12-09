import numpy as np

from operators import (
    convection_u,
    convection_v,
    laplacian,
    divergence,
    pressure_gradient,
    convection_terms,
    velocity_laplacians
)

from poisson import solve_poisson


def predict_velocity(u, v, p, nu, dt, dx, dy, ghosts, rho=1.0):
    """
    Calculate intermediate MAC-grid velocities using Forward Euler.
    Boundary ghost values are supplied by the benchmark.
    """
    if nu < 0:
        raise ValueError("Viscosity cannot be negative.")
    if rho <= 0:
        raise ValueError("Density must be positive.")
    if dt <= 0 or dx <= 0 or dy <= 0:
        raise ValueError("Time step and grid spacing must be positive.")

    # Calculate MAC-grid convection and diffusion
    conv_u, conv_v = convection_terms(u, v, dx, dy, ghosts)
    lap_u, lap_v = velocity_laplacians(u, v, dx, dy, ghosts)

    # Calculate pressure gradients at the velocity faces
    grad_p_x, grad_p_y = pressure_gradient(p, dx, dy)

    # Copy current velocities
    u_star = u.copy()
    v_star = v.copy()

    # Update all interior horizontal velocity faces
    u_star[:, 1:-1] += dt * (
        -conv_u - grad_p_x / rho + nu * lap_u
    )

    # Update all interior vertical velocity faces
    v_star[1:-1, :] += dt * (
        -conv_v - grad_p_y / rho + nu * lap_v
    )

    return u_star, v_star

def project_velocity(u_star, v_star, dt, dx, dy, rho=1.0):
    """
    Correct intermediate velocities using the pressure correction.
    """
    if rho <= 0:
        raise ValueError("Density must be positive.")
    if dt <= 0:
        raise ValueError("Time step must be positive.")

    Ny, Nx_plus_1 = u_star.shape
    Nx = Nx_plus_1 - 1
    Ny_cells = Ny

    # Divergence before projection
    div_before = divergence(u_star, v_star, dx, dy)

    # Pressure-correction Poisson equation
    rhs = rho * div_before / dt
    phi = solve_poisson(rhs, Nx, Ny_cells, dx, dy)

    # Pressure-correction gradients
    grad_x, grad_y = pressure_gradient(phi, dx, dy)

    # Correct interior velocity faces
    u_new = u_star.copy()
    v_new = v_star.copy()

    u_new[:, 1:-1] -= (dt / rho) * grad_x
    v_new[1:-1, :] -= (dt / rho) * grad_y

    # Divergence after projection
    div_after = divergence(u_new, v_new, dx, dy)

    return u_new, v_new, phi, div_before, div_after

def projection_step(u, v, p, nu, dt, dx, dy, ghosts, rho=1.0):
    """
    Perform one complete projection-method time step.
    """

    # 1. Calculate intermediate velocities
    u_star, v_star = predict_velocity(
        u, v, p, nu, dt, dx, dy, ghosts, rho
    )

    # 2. Project intermediate velocities
    u_new, v_new, phi, div_before, div_after = project_velocity(
        u_star, v_star, dt, dx, dy, rho
    )

    # 3. Update pressure
    p_new = p + phi

    return u_new, v_new, p_new, phi, div_before, div_after
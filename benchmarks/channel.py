
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


def apply_channel_boundary_conditions(
    u, v, dy, H=1.0, Umax=1.0,
    outlet_mode="zero_gradient"
):
    """
    Channel boundary conditions.

    Outlet modes:
        zero_gradient: constant extrapolation
        linear_extrapolation: linear extrapolation
    """

    Ny, Nx_plus_1 = u.shape

    y = (np.arange(Ny) + 0.5) * dy

    # Parabolic inlet profile
    u[:, 0] = 4.0 * Umax * (y / H) * (1.0 - y / H)

    # No-slip walls: zero normal velocity
    v[0, :] = 0.0
    v[-1, :] = 0.0

    # Outlet horizontal velocity
    if outlet_mode == "zero_gradient":
        u[:, -1] = u[:, -2]

    elif outlet_mode == "linear_extrapolation":
        u[:, -1] = 2.0 * u[:, -2] - u[:, -3]

    else:
        raise ValueError("Unknown outlet mode")

    # Ghost values for tangential wall velocities
    u_bottom_ghost = -u[0, :]
    u_top_ghost = -u[-1, :]

    # Inlet vertical velocity
    v_left_ghost = -v[:, 0]

    # Outlet vertical velocity ghost values
    if outlet_mode == "zero_gradient":
        v_right_ghost = v[:, -1].copy()

    else:
        v_right_ghost = 2.0 * v[:, -1] - v[:, -2]

    return (
        u_bottom_ghost,
        u_top_ghost,
        v_left_ghost,
        v_right_ghost
    )


def solve_channel_poisson(rhs, p, Nx, Ny, dx, dy, p_out=0.0):
    """
    Solve the pressure-correction Poisson equation.

    Neumann conditions:
        inlet, top wall and bottom wall.

    Dirichlet condition at outlet:
        phi = p_out - p_outlet_cell
    """

    n = Nx * Ny
    A = lil_matrix((n, n))
    b = rhs.astype(float).copy().reshape(-1)

    for j in range(Ny):
        for i in range(Nx):

            k = j * Nx + i
            diagonal = 0.0

            # Left neighbour: Neumann at inlet
            if i > 0:
                coeff = 1.0 / dx**2
                A[k, k - 1] = coeff
                diagonal -= coeff

            # Right neighbour
            if i < Nx - 1:
                coeff = 1.0 / dx**2
                A[k, k + 1] = coeff
                diagonal -= coeff

            else:
                # Dirichlet condition at outlet face
                coeff = 2.0 / dx**2
                diagonal -= coeff

                phi_boundary = p_out - p[j, i]
                b[k] -= coeff * phi_boundary

            # Bottom neighbour: Neumann wall
            if j > 0:
                coeff = 1.0 / dy**2
                A[k, k - Nx] = coeff
                diagonal -= coeff

            # Top neighbour: Neumann wall
            if j < Ny - 1:
                coeff = 1.0 / dy**2
                A[k, k + Nx] = coeff
                diagonal -= coeff

            A[k, k] = diagonal

    phi = spsolve(A.tocsr(), b)

    return phi.reshape((Ny, Nx))


def channel_predict_velocity(
    u, v, p, nu, dt, dx, dy, ghosts,
    H=1.0, Umax=1.0, rho=1.0,
    outlet_mode="zero_gradient"
):
    """Calculate intermediate velocities for channel flow."""

    from operators import (
        convection_terms,
        velocity_laplacians,
        pressure_gradient
    )

    conv_u, conv_v = convection_terms(
        u, v, dx, dy, ghosts
    )

    lap_u, lap_v = velocity_laplacians(
        u, v, dx, dy, ghosts
    )

    grad_p_x, grad_p_y = pressure_gradient(
        p, dx, dy
    )

    u_star = u.copy()
    v_star = v.copy()

    u_star[:, 1:-1] += dt * (
        -conv_u - grad_p_x / rho + nu * lap_u
    )

    v_star[1:-1, :] += dt * (
        -conv_v - grad_p_y / rho + nu * lap_v
    )

    apply_channel_boundary_conditions(
        u_star, v_star, dy, H, Umax,
        outlet_mode=outlet_mode
    )

    return u_star, v_star


def channel_project_velocity(
    u_star, v_star, p, dt, dx, dy,
    rho=1.0, p_out=0.0
):
    """
    Project intermediate velocities onto a divergence-free field.

    The corrected outlet velocity remains free to adjust.
    """

    from operators import divergence, pressure_gradient

    if dt <= 0 or rho <= 0:
        raise ValueError("dt and rho must be positive.")

    Ny, Nx_plus_1 = u_star.shape
    Nx = Nx_plus_1 - 1

    # Divergence before projection
    div_before = divergence(
        u_star, v_star, dx, dy
    )

    # Pressure-correction equation
    rhs = rho * div_before / dt

    phi = solve_channel_poisson(
        rhs, p, Nx, Ny, dx, dy, p_out
    )

    grad_phi_x, grad_phi_y = pressure_gradient(
        phi, dx, dy
    )

    u_new = u_star.copy()
    v_new = v_star.copy()

    # Correct interior horizontal velocities
    u_new[:, 1:-1] -= (dt / rho) * grad_phi_x

    # Correct outlet horizontal velocity
    phi_boundary = p_out - p[:, -1]

    grad_phi_outlet = (
        2.0 * (phi_boundary - phi[:, -1]) / dx
    )

    u_new[:, -1] -= (dt / rho) * grad_phi_outlet

    # Correct interior vertical velocities
    v_new[1:-1, :] -= (dt / rho) * grad_phi_y

    # Do not reset the outlet velocity after projection.
    # It must remain free to adjust.

    div_after = divergence(
        u_new, v_new, dx, dy
    )

    return (
        u_new, v_new, phi,
        div_before, div_after
    )


def channel_step(
    u, v, p, nu, dt, dx, dy, ghosts,
    H=1.0, Umax=1.0, rho=1.0,
    p_out=0.0, outlet_mode="zero_gradient"
):
    """Perform one complete channel-flow projection step."""

    u_star, v_star = channel_predict_velocity(
        u, v, p, nu, dt, dx, dy, ghosts,
        H=H, Umax=Umax, rho=rho,
        outlet_mode=outlet_mode
    )

    (
        u_new, v_new, phi,
        div_before, div_after
    ) = channel_project_velocity(
        u_star, v_star, p, dt, dx, dy,
        rho=rho, p_out=p_out
    )

    p_new = p + phi

    return (
        u_new, v_new, p_new,
        phi, div_before, div_after
    )

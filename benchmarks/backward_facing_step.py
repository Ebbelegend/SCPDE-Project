
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt

def create_fluid_mask(grid, Ls=1.0, Hs=0.5):
    """
    Create a mask identifying fluid cells in a backward-facing step.

    True  = fluid cell
    False = solid cell
    """
    X, Y = np.meshgrid(grid.xc, grid.yc)

    solid = (X < Ls) & (Y < Hs)

    return ~solid


def create_velocity_masks(fluid):
    """
    Create masks for the interior MAC velocity locations.

    True = velocity location belongs to the fluid.
    False = velocity location lies inside solid or on a
            fluid-solid face where normal velocity is zero.
    """

    # Horizontal velocity locations between neighbouring cells.
    u_mask = fluid[:, :-1] & fluid[:, 1:]

    # Vertical velocity locations between neighbouring cells.
    v_mask = fluid[:-1, :] & fluid[1:, :]

    return u_mask, v_mask


def step_velocity_laplacians(u, v, dx, dy, fluid, ghosts,
                             Ls=1.0, Hs=0.5):
    """
    Calculate velocity Laplacians for the backward-facing step.

    Uses reflected ghost values to impose tangential no-slip
    conditions at the horizontal and vertical step walls.
    """

    u_bottom, u_top, v_left, v_right = ghosts

    Ny, Nx_plus_1 = u.shape
    Nx = Nx_plus_1 - 1

    i_step = int(round(Ls / dx))
    j_step = int(round(Hs / dy))

    # Extend u with external bottom and top ghost rows.
    u_ext = np.zeros((Ny + 2, Nx + 1))
    u_ext[1:-1, :] = u
    u_ext[0, :] = u_bottom
    u_ext[-1, :] = u_top

    # Extend v with external left and right ghost columns.
    v_ext = np.zeros((Ny + 1, Nx + 2))
    v_ext[:, 1:-1] = v
    v_ext[:, 0] = v_left
    v_ext[:, -1] = v_right

    # No-slip at the horizontal step wall:
    # reflect horizontal velocity across y = Hs.
    u_ext[j_step, 1:i_step] = -u[j_step, 1:i_step]

    # No-slip at the vertical step wall:
    # reflect vertical velocity across x = Ls.
    v_ext[1:j_step, i_step] = -v[1:j_step, i_step]

    # Calculate horizontal velocity Laplacian.
    lap_u = (
        (u[:, 2:] - 2 * u[:, 1:-1] + u[:, :-2]) / dx**2
        + (u_ext[2:, 1:-1] - 2 * u[:, 1:-1]
           + u_ext[:-2, 1:-1]) / dy**2
    )

    # Calculate vertical velocity Laplacian.
    lap_v = (
        (v[2:, :] - 2 * v[1:-1, :] + v[:-2, :]) / dy**2
        + (v_ext[1:-1, 2:] - 2 * v[1:-1, :]
           + v_ext[1:-1, :-2]) / dx**2
    )

    # Exclude velocity locations adjacent to solid cells.
    u_mask, v_mask = create_velocity_masks(fluid)
    lap_u[~u_mask] = 0.0
    lap_v[~v_mask] = 0.0

    return lap_u, lap_v



def step_convection_terms(u, v, dx, dy, fluid, ghosts,
                          Ls=1.0, Hs=0.5):
    """
    Calculate convection terms for the backward-facing step,
    including reflected ghost values at the internal walls.
    """

    u_bottom, u_top, v_left, v_right = ghosts

    Ny, Nx_plus_1 = u.shape
    Nx = Nx_plus_1 - 1

    i_step = int(round(Ls / dx))
    j_step = int(round(Hs / dy))

    # Extend u with external ghost rows.
    u_ext = np.zeros((Ny + 2, Nx + 1))
    u_ext[1:-1, :] = u
    u_ext[0, :] = u_bottom
    u_ext[-1, :] = u_top

    # Extend v with external ghost columns.
    v_ext = np.zeros((Ny + 1, Nx + 2))
    v_ext[:, 1:-1] = v
    v_ext[:, 0] = v_left
    v_ext[:, -1] = v_right

    # Reflect tangential velocities at the internal walls.
    u_ext[j_step, 1:i_step] = -u[j_step, 1:i_step]
    v_ext[1:j_step, i_step] = -v[1:j_step, i_step]

    # Horizontal velocity convection.
    du_dx = (u[:, 2:] - u[:, :-2]) / (2 * dx)
    du_dy = (
        u_ext[2:, 1:-1] - u_ext[:-2, 1:-1]
    ) / (2 * dy)

    v_at_u = 0.25 * (
        v[:-1, :-1] + v[:-1, 1:]
        + v[1:, :-1] + v[1:, 1:]
    )

    conv_u = u[:, 1:-1] * du_dx + v_at_u * du_dy

    # Vertical velocity convection.
    dv_dx = (
        v_ext[1:-1, 2:] - v_ext[1:-1, :-2]
    ) / (2 * dx)

    dv_dy = (v[2:, :] - v[:-2, :]) / (2 * dy)

    u_at_v = 0.25 * (
        u[:-1, :-1] + u[:-1, 1:]
        + u[1:, :-1] + u[1:, 1:]
    )

    conv_v = u_at_v * dv_dx + v[1:-1, :] * dv_dy

    # Exclude inactive velocity locations.
    u_mask, v_mask = create_velocity_masks(fluid)
    conv_u[~u_mask] = 0.0
    conv_v[~v_mask] = 0.0

    return conv_u, conv_v



def predict_step_velocity(
    u, v, p, nu, dt, dx, dy, fluid, ghosts, rho=1.0
):
    """
    Calculate intermediate velocities for the backward-facing step.
    """

    from operators import pressure_gradient

    if nu < 0 or rho <= 0 or dt <= 0:
        raise ValueError("Invalid viscosity, density or time step.")

    # Calculate convection and diffusion.
    conv_u, conv_v = step_convection_terms(
        u, v, dx, dy, fluid, ghosts
    )

    lap_u, lap_v = step_velocity_laplacians(
        u, v, dx, dy, fluid, ghosts
    )

    # Calculate pressure gradients.
    grad_p_x, grad_p_y = pressure_gradient(p, dx, dy)

    u_star = u.copy()
    v_star = v.copy()

    # Update interior horizontal velocity faces.
    u_star[:, 1:-1] += dt * (
        -conv_u - grad_p_x / rho + nu * lap_u
    )

    # Update interior vertical velocity faces.
    v_star[1:-1, :] += dt * (
        -conv_v - grad_p_y / rho + nu * lap_v
    )
    # Approximate zero-gradient outlet condition for the predictor only.
    u_star[:, -1] = u_star[:, -2]

    # Enforce zero normal velocity at solid faces.
    u_mask, v_mask = create_velocity_masks(fluid)
    u_star[:, 1:-1][~u_mask] = 0.0
    v_star[1:-1, :][~v_mask] = 0.0

    return u_star, v_star


def backward_facing_step_step(
    u, v, p, nu, dt, dx, dy, fluid, ghosts, rho=1.0
):
    """
    Perform one complete backward-facing-step time step.
    """

    # 1. Predict intermediate velocities.
    u_star, v_star = predict_step_velocity(
        u, v, p, nu, dt, dx, dy, fluid, ghosts, rho
    )

    # 2. Project intermediate velocities.
    u_new, v_new, phi, div_before, div_after = (
        project_step_velocity(
            u_star, v_star, dt, dx, dy, fluid, rho
        )
    )

    # 3. Update pressure.
    p_new = p + phi

    return u_new, v_new, p_new, phi, div_before, div_after


def run_backward_facing_step(
    grid, nu, dt, steps, Umax=1.0, Ls=1.0, Hs=0.5
):
    """
    Run a backward-facing-step simulation.
    """

    fluid = create_fluid_mask(grid, Ls, Hs)

    u, v, p = grid.create_fields()

    divergence_history = []

    for step in range(steps):

        ghosts = apply_step_boundary_conditions(
            u, v, grid.dx, grid.dy,
            Ls=Ls, H=grid.H, Hs=Hs, Umax=Umax
        )

        u, v, p, phi, div_before, div_after = (
            backward_facing_step_step(
                u, v, p, nu, dt,
                grid.dx, grid.dy,
                fluid, ghosts
            )
        )

        divergence_history.append(
            np.max(np.abs(div_after[fluid]))
        )

        if (step + 1) % 100 == 0:
            print(
                f"Step {step + 1}/{steps}, "
                f"max divergence = {divergence_history[-1]:.6e}"
            )

    return u, v, p, fluid, np.array(divergence_history)


def solve_step_poisson(rhs, fluid, dx, dy):
    """
    Solve the pressure-correction Poisson equation using
    fluid cells only.

    Solid boundaries: zero pressure-correction flux.
    Outlet: zero pressure correction.
    """

    Ny, Nx = fluid.shape

    if rhs.shape != fluid.shape:
        raise ValueError("RHS and fluid mask must have matching shapes.")

    if dx <= 0 or dy <= 0:
        raise ValueError("Grid spacing must be positive.")

    # Assign a unique equation number to every fluid cell.
    cell_ids = -np.ones((Ny, Nx), dtype=int)
    cell_ids[fluid] = np.arange(np.sum(fluid))

    n_fluid = int(np.sum(fluid))
    A = lil_matrix((n_fluid, n_fluid))
    b = rhs[fluid].astype(float).copy()

    for j in range(Ny):
        for i in range(Nx):

            if not fluid[j, i]:
                continue

            k = cell_ids[j, i]
            diagonal = 0.0

            # Left neighbour
            if i > 0 and fluid[j, i - 1]:
                coeff = 1.0 / dx**2
                A[k, cell_ids[j, i - 1]] = coeff
                diagonal -= coeff

            # Right neighbour
            if i < Nx - 1 and fluid[j, i + 1]:
                coeff = 1.0 / dx**2
                A[k, cell_ids[j, i + 1]] = coeff
                diagonal -= coeff

            elif i == Nx - 1:
                # Outlet: phi = 0 at the boundary face.
                diagonal -= 2.0 / dx**2

            # Bottom neighbour
            if j > 0 and fluid[j - 1, i]:
                coeff = 1.0 / dy**2
                A[k, cell_ids[j - 1, i]] = coeff
                diagonal -= coeff

            # Top neighbour
            if j < Ny - 1 and fluid[j + 1, i]:
                coeff = 1.0 / dy**2
                A[k, cell_ids[j + 1, i]] = coeff
                diagonal -= coeff

            A[k, k] = diagonal

    phi_fluid = spsolve(A.tocsr(), b)

    phi = np.zeros((Ny, Nx))
    phi[fluid] = phi_fluid

    return phi


def project_step_velocity(u_star, v_star, dt, dx, dy, fluid, rho=1.0):
    """
    Project intermediate velocities onto a divergence-free field.

    Pressure correction is applied only across fluid-fluid faces.
    The outlet velocity is corrected using phi = 0 at the outlet.
    """

    from operators import divergence, pressure_gradient

    if rho <= 0 or dt <= 0:
        raise ValueError("Density and time step must be positive.")

    Ny, Nx = fluid.shape

    # Calculate divergence in the fluid cells.
    div_before = divergence(u_star, v_star, dx, dy)

    # Solve the pressure-correction equation.
    rhs = rho * div_before / dt
    rhs[~fluid] = 0.0

    phi = solve_step_poisson(rhs, fluid, dx, dy)

    # Calculate pressure gradients between neighbouring cells.
    grad_x, grad_y = pressure_gradient(phi, dx, dy)

    u_new = u_star.copy()
    v_new = v_star.copy()

    # Correct horizontal faces only when both adjacent cells are fluid.
    u_mask, v_mask = create_velocity_masks(fluid)

    u_new[:, 1:-1][u_mask] -= (
        dt / rho * grad_x[u_mask]
    )

    # Correct vertical faces only when both adjacent cells are fluid.
    v_new[1:-1, :][v_mask] -= (
        dt / rho * grad_y[v_mask]
    )

    # Correct the outlet horizontal velocity.
    # phi = 0 at the outlet boundary, which is half a cell
    # away from the last pressure-cell centre.
    outlet_rows = fluid[:, -1]

    u_new[outlet_rows, -1] += (
        2.0 * dt / (rho * dx) * phi[outlet_rows, -1]
    )

    # Calculate divergence after projection.
    div_after = divergence(u_new, v_new, dx, dy)

    return u_new, v_new, phi, div_before, div_after


def apply_step_boundary_conditions(
    u, v, dx, dy, Ls=1.0, H=1.0, Hs=0.5, Umax=1.0
):
    """
    Apply normal velocity conditions and external ghost values
    for the backward-facing step.
    """

    Ny, Nx_plus_1 = u.shape
    Nx = Nx_plus_1 - 1

    # Find the grid indices of the step boundaries.
    i_step = int(round(Ls / dx))
    j_step = int(round(Hs / dy))

    # Inlet: parabolic profile above the step.
    y = (np.arange(Ny) + 0.5) * dy
    inlet = y > Hs

    u[:, 0] = 0.0
    u[inlet, 0] = (
        4.0 * Umax
        * ((y[inlet] - Hs) / (H - Hs))
        * (1.0 - (y[inlet] - Hs) / (H - Hs))
    )

    # No penetration at the inlet.
    

    # No penetration at the upper and lower walls.
    v[0, :] = 0.0
    v[-1, :] = 0.0

    # No penetration through the vertical step face.
    u[:j_step, i_step] = 0.0

    # No penetration through the horizontal step top.
    v[j_step, :i_step] = 0.0

    # Normal velocity is zero inside the solid region.
    u[:j_step, :i_step + 1] = 0.0
    v[:j_step + 1, :i_step] = 0.0

    # Tangential no-slip ghost values at the outer horizontal walls.
    u_bottom_ghost = -u[0, :]
    u_top_ghost = -u[-1, :]

    # Inlet and outlet ghost values for vertical velocity.
    v_left_ghost = -v[:, 0]
    v_right_ghost = v[:, -1].copy()

    # Approximate zero-gradient outlet condition for horizontal velocity.
    

    return (
        u_bottom_ghost,
        u_top_ghost,
        v_left_ghost,
        v_right_ghost
    )




if __name__ == "__main__":
    from grid import MACGrid

    # Task 7D: Outlet location sensitivity (L = 8)

    # Keep the same grid spacing as the original simulations
    extended_grid = MACGrid(L=8.0, H=1.0, Nx=160, Ny=20)

    extended_results = {}

    for Re in [100, 200]:
        Umax = 1.0
        Lref = 0.5
        nu = Umax * Lref / Re

        print(f"\nRunning extended domain: Re = {Re}")

        u, v, p, fluid, div_history = run_backward_facing_step(
            grid=extended_grid,
            nu=nu,
            dt=0.001,
            steps=5000,
            Umax=Umax
        )

        q_in = np.sum(u[:, 0]) * extended_grid.dy
        q_out = np.sum(u[:, -1]) * extended_grid.dy

        # Estimate reattachment location
        near_wall_u = u[0, :]
        downstream = np.where(extended_grid.xu > 1.0)[0]

        reattachment_x = None

        for i in downstream[:-1]:
            if near_wall_u[i] < 0 and near_wall_u[i + 1] >= 0:
                x1, x2 = extended_grid.xu[i:i+2]
                u1, u2 = near_wall_u[i:i+2]

                reattachment_x = x1 - u1 * (x2 - x1) / (u2 - u1)
                break

        extended_results[Re] = {
            "u": u,
            "v": v,
            "p": p,
            "fluid": fluid,
            "divergence": div_history,
            "inlet_flow": q_in,
            "outlet_flow": q_out,
            "reattachment_x": reattachment_x
        }

        print("Maximum divergence:", div_history[-1])
        print("Inlet flow:", q_in)
        print("Outlet flow:", q_out)

        if reattachment_x is not None:
            print("Reattachment x:", reattachment_x)
            print("Reattachment distance:", reattachment_x - 1.0)
        else:
            print("No reattachment sign change detected.")




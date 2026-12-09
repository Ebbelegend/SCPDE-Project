
import numpy as np
import pytest

from grid import MACGrid
from operators import (
    divergence,
    pressure_gradient,
    velocity_laplacians,
    convection_terms,
)
from benchmarks.cavity import apply_cavity_boundary_conditions
from solver import predict_velocity, projection_step
from poisson import build_poisson_matrix, solve_poisson

@pytest.fixture
def grid():
    return MACGrid(L=1.0, H=1.0, Nx=6, Ny=5)


def test_mac_grid_shapes(grid):
    u, v, p = grid.create_fields()

    assert u.shape == (5, 7)
    assert v.shape == (6, 6)
    assert p.shape == (5, 6)


def test_divergence_of_linear_velocity(grid):
    u, v, p = grid.create_fields()

    u[:] = np.broadcast_to(grid.xu, u.shape)
    v[:] = np.broadcast_to(2 * grid.yv[:, None], v.shape)

    div = divergence(u, v, grid.dx, grid.dy)

    assert div.shape == (5, 6)
    assert np.allclose(div, 3.0)


def test_pressure_gradient_of_linear_pressure(grid):
    u, v, p = grid.create_fields()

    X, Y = np.meshgrid(grid.xc, grid.yc)
    p = 2 * X + 3 * Y

    grad_x, grad_y = pressure_gradient(p, grid.dx, grid.dy)

    assert grad_x.shape == (5, 5)
    assert grad_y.shape == (4, 6)
    assert np.allclose(grad_x, 2.0)
    assert np.allclose(grad_y, 3.0)


def test_velocity_operator_shapes(grid):
    u, v, p = grid.create_fields()

    ghosts = apply_cavity_boundary_conditions(
        u, v, lid_velocity=1.0
    )

    conv_u, conv_v = convection_terms(
        u, v, grid.dx, grid.dy, ghosts
    )

    lap_u, lap_v = velocity_laplacians(
        u, v, grid.dx, grid.dy, ghosts
    )

    assert conv_u.shape == (5, 5)
    assert conv_v.shape == (4, 6)
    assert lap_u.shape == (5, 5)
    assert lap_v.shape == (4, 6)

    assert all(
        np.all(np.isfinite(a))
        for a in (conv_u, conv_v, lap_u, lap_v)
    )


def test_convection_of_stationary_velocity_is_zero(grid):
    u, v, p = grid.create_fields()

    ghosts = apply_cavity_boundary_conditions(
        u, v, lid_velocity=1.0
    )

    conv_u, conv_v = convection_terms(
        u, v, grid.dx, grid.dy, ghosts
    )

    assert np.allclose(conv_u, 0.0)
    assert np.allclose(conv_v, 0.0)


def test_predictor_includes_pressure_gradient(grid):
    u, v, p = grid.create_fields()

    X, Y = np.meshgrid(grid.xc, grid.yc)
    p = 2 * X + 3 * Y

    ghosts = apply_cavity_boundary_conditions(
        u, v, lid_velocity=0.0
    )

    u_star, v_star = predict_velocity(
        u, v, p,
        nu=0.0,
        dt=0.001,
        dx=grid.dx,
        dy=grid.dy,
        ghosts=ghosts
    )

    assert np.allclose(u_star[:, 1:-1], -0.002)
    assert np.allclose(v_star[1:-1, :], -0.003)


def test_complete_projection_step(grid):
    u, v, p = grid.create_fields()

    ghosts = apply_cavity_boundary_conditions(
        u, v, lid_velocity=1.0
    )

    u_new, v_new, p_new, phi, div_before, div_after = (
        projection_step(
            u, v, p,
            nu=0.004,
            dt=0.001,
            dx=grid.dx,
            dy=grid.dy,
            ghosts=ghosts
        )
    )

    assert u_new.shape == (5, 7)
    assert v_new.shape == (6, 6)
    assert p_new.shape == (5, 6)

    assert np.all(np.isfinite(u_new))
    assert np.all(np.isfinite(v_new))
    assert np.all(np.isfinite(p_new))
    assert np.all(np.isfinite(phi))


def test_projection_reduces_divergence(grid):
    u, v, p = grid.create_fields()

    ghosts = apply_cavity_boundary_conditions(
        u, v, lid_velocity=1.0
    )

    _, _, _, _, div_before, div_after = projection_step(
        u, v, p,
        nu=0.004,
        dt=0.001,
        dx=grid.dx,
        dy=grid.dy,
        ghosts=ghosts
    )

    assert np.max(np.abs(div_before)) > 0
    assert np.max(np.abs(div_after)) < 1e-10


def test_projection_preserves_normal_wall_velocities(grid):
    u, v, p = grid.create_fields()

    ghosts = apply_cavity_boundary_conditions(
        u, v, lid_velocity=1.0
    )

    u_new, v_new, *_ = projection_step(
        u, v, p,
        nu=0.004,
        dt=0.001,
        dx=grid.dx,
        dy=grid.dy,
        ghosts=ghosts
    )

    assert np.allclose(u_new[:, 0], 0.0)
    assert np.allclose(u_new[:, -1], 0.0)
    assert np.allclose(v_new[0, :], 0.0)
    assert np.allclose(v_new[-1, :], 0.0)


def test_poisson_solver_recovers_known_solution(grid):
    A = build_poisson_matrix(
        grid.Nx, grid.Ny, grid.dx, grid.dy
    )

    # Create a known pressure-correction field.
    exact_phi = np.arange(
        grid.Nx * grid.Ny, dtype=float
    ).reshape(grid.Ny, grid.Nx)

    # Pin the reference cell to zero.
    exact_phi[0, 0] = 0.0

    # Generate an RHS from the known solution.
    rhs = (A @ exact_phi.ravel()).reshape(
        grid.Ny, grid.Nx
    )

    # Solve the Poisson equation.
    computed_phi = solve_poisson(
        rhs, grid.Nx, grid.Ny, grid.dx, grid.dy
    )

    # Calculate the residual.
    residual = A @ computed_phi.ravel() - rhs.ravel()

    assert np.allclose(computed_phi, exact_phi, atol=1e-10)
    assert np.max(np.abs(residual)) < 1e-10
    assert computed_phi[0, 0] == pytest.approx(0.0)


def test_projection_poisson_residual(grid):
    u, v, p = grid.create_fields()

    ghosts = apply_cavity_boundary_conditions(
        u, v, lid_velocity=1.0
    )

    dt = 0.001

    _, _, _, phi, div_before, div_after = projection_step(
        u, v, p,
        nu=0.004,
        dt=dt,
        dx=grid.dx,
        dy=grid.dy,
        ghosts=ghosts
    )

    A = build_poisson_matrix(
        grid.Nx, grid.Ny, grid.dx, grid.dy
    )

    rhs = (div_before / dt).ravel()
    residual = A @ phi.ravel() - rhs

    # Ignore the pinned reference-cell equation.
    assert np.max(np.abs(residual[1:])) < 1e-10
    assert np.max(np.abs(div_after)) < 1e-10



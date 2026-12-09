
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

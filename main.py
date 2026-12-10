
import os
import numpy as np

from grid import MACGrid
from benchmarks.channel import (
    apply_channel_boundary_conditions,
    channel_step
)

# Physical parameters
L = 4.0
H = 1.0
Umax = 1.0
nu = 0.01
rho = 1.0
p_out = 0.0

# Grid parameters
Nx = 40
Ny = 20

# Time parameters
dt = 0.0001
num_steps = 50000

# Outlet experiment
outlet_mode = "linear_extrapolation"

# Create grid
grid = MACGrid(L=L, H=H, Nx=Nx, Ny=Ny)
u, v, p = grid.create_fields()

# Initialise velocity
y = grid.yc
initial_profile = (
    4.0 * Umax * (y / H) * (1.0 - y / H)
)

u[:, :] = initial_profile[:, None]

apply_channel_boundary_conditions(
    u, v, grid.dy, H, Umax,
    outlet_mode=outlet_mode
)

os.makedirs("results", exist_ok=True)

print(f"Channel grid: {Nx} x {Ny}")
print(f"Outlet treatment: {outlet_mode}")
print(f"Time step: {dt}")
print(f"Number of steps: {num_steps}")
print(f"Final simulation time: {dt * num_steps}")
print()

previous_u = u.copy()
previous_v = v.copy()

# Time integration
for step in range(1, num_steps + 1):

    ghosts = apply_channel_boundary_conditions(
        u, v, grid.dy, H, Umax,
        outlet_mode=outlet_mode
    )

    (
        u_new, v_new, p_new,
        phi, div_before, div_after
    ) = channel_step(
        u, v, p, nu, dt,
        grid.dx, grid.dy, ghosts,
        H=H, Umax=Umax,
        rho=rho, p_out=p_out,
        outlet_mode=outlet_mode
    )

    u, v, p = u_new, v_new, p_new

    if step % 5000 == 0:

        change = np.sqrt(
            np.linalg.norm(u - previous_u)**2
            + np.linalg.norm(v - previous_v)**2
        )

        velocity_norm = np.sqrt(
            np.linalg.norm(u)**2
            + np.linalg.norm(v)**2
        )

        relative_change = change / max(
            velocity_norm, 1e-14
        )

        max_div = np.max(np.abs(div_after))

        print(
            f"Step {step}: "
            f"relative change = {relative_change:.6e}, "
            f"max divergence = {max_div:.3e}"
        )

        previous_u = u.copy()
        previous_v = v.copy()

# Final diagnostics
qin = np.sum(u[:, 0]) * grid.dy
qout = np.sum(u[:, -1]) * grid.dy

max_divergence = np.max(np.abs(div_after))

print("\nSimulation finished.")
print(f"Inlet flux: {qin:.8f}")
print(f"Outlet flux: {qout:.8f}")
print(f"Flux difference: {abs(qin-qout):.8e}")
print(f"Maximum divergence: {max_divergence:.8e}")
print(f"Maximum horizontal velocity: {np.max(np.abs(u)):.6f}")
print(f"Maximum vertical velocity: {np.max(np.abs(v)):.6f}")

print(
    "All velocities finite:",
    np.all(np.isfinite(u)) and np.all(np.isfinite(v))
)

np.savez(
    "results/channel_40x20_extrapolation.npz",
    u=u,
    v=v,
    p=p,
    x=grid.xc,
    y=grid.yc,
    dx=grid.dx,
    dy=grid.dy,
    dt=dt,
    nu=nu,
    steps=num_steps
)

print("Results saved to results/channel_40x20_extrapolation.npz")

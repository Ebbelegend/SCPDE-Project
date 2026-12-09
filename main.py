
import numpy as np

from grid import MACGrid
from benchmarks.cavity import (
    apply_cavity_boundary_conditions,
    cavity_predict_velocity,
    cavity_project_velocity
)

# Physical parameters
L = 1.0
H = 1.0
U = 1.0
Re = 250.0
nu = U * L / Re
rho = 1.0

# Grid parameters
Nx = 10
Ny = 10

# Time parameters
dt = 0.0005
num_steps = 10000

# Create grid and initialise fields
grid = MACGrid(L=L, H=H, Nx=Nx, Ny=Ny)
u, v, p = grid.create_fields()

max_divergence = 0.0

print(f"Grid: {Nx} x {Ny}")
print(f"Reynolds number: {Re}")
print(f"Viscosity: {nu}")
print(f"Time step: {dt}")
print(f"Number of steps: {num_steps}")
print()
previous_u = u.copy()
previous_v = v.copy()
# Time integration
for step in range(1, num_steps + 1):

    ghosts = apply_cavity_boundary_conditions(u, v, U)

    u_star, v_star = cavity_predict_velocity(
        u, v, p, nu, dt,
        grid.dx, grid.dy,
        lid_velocity=U,
        rho=rho
    )

    u_new, v_new, phi, div_before, div_after = (
        cavity_project_velocity(
            u_star, v_star, dt,
            grid.dx, grid.dy
        )
    )

    p_new = p + phi

    u, v, p = u_new, v_new, p_new

    max_divergence = np.max(np.abs(div_after))

    if step % 100 == 0:
        change_u = np.linalg.norm(u - previous_u)
        change_v = np.linalg.norm(v - previous_v)

        current_norm = np.sqrt(
            np.linalg.norm(u)**2 + np.linalg.norm(v)**2
        )

        previous_norm = np.sqrt(
            np.linalg.norm(previous_u)**2
            + np.linalg.norm(previous_v)**2
        )

        relative_change = np.sqrt(
            change_u**2 + change_v**2
        ) / max(current_norm, 1e-14)

        print(
            f"Step {step}: "
            f"relative velocity change = {relative_change:.6e}, "
            f"max divergence = {max_divergence:.3e}"
        )

        previous_u = u.copy()
        previous_v = v.copy()

print("\nSimulation finished.")
print("Final maximum divergence:", max_divergence)
print("Maximum horizontal velocity:", np.max(np.abs(u)))
print("Maximum vertical velocity:", np.max(np.abs(v)))
print("All velocities finite:",
      np.all(np.isfinite(u)) and np.all(np.isfinite(v)))

np.savez(
    "results/cavity_10x10_dt0005.npz",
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

print("Results saved to results/cavity_10x10_dt0005.npz")

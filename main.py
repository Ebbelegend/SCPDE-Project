import numpy as np
from grid import MACGrid
from solver import projection_step
from benchmarks.cavity import apply_cavity_boundary_conditions

grid = MACGrid(L=1.0, H=1.0, Nx=6, Ny=5)
u, v, p = grid.create_fields()

# Start with zero velocity and pressure
ghosts = apply_cavity_boundary_conditions(
    u, v, lid_velocity=1.0
)

u_new, v_new, p_new, phi, div_before, div_after = projection_step(
    u, v, p,
    nu=0.004,
    dt=0.001,
    dx=grid.dx,
    dy=grid.dy,
    ghosts=ghosts,
    rho=1.0
)

print("New u shape:", u_new.shape)
print("New v shape:", v_new.shape)
print("New pressure shape:", p_new.shape)

print("\nMaximum divergence before:",
      np.max(np.abs(div_before)))

print("Maximum divergence after:",
      np.max(np.abs(div_after)))

print("\nPressure correction finite:",
      np.all(np.isfinite(phi)))

print("All velocities finite:",
      np.all(np.isfinite(u_new)) and np.all(np.isfinite(v_new)))

print("Normal wall velocities zero:",
      np.allclose(u_new[:, [0, -1]], 0.0)
      and np.allclose(v_new[[0, -1], :], 0.0))
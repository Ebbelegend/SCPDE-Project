from grid import MACGrid
from operators import convection_u, convection_v

import numpy as np

# Use a slightly larger grid for the convection test
grid = MACGrid(L=1.0, H=1.0, Nx=6, Ny=5)

u, v, p = grid.create_fields()

# Set constant velocities
u[:] = 2.0
v[:] = 3.0

conv_u = convection_u(u, v, grid.dx, grid.dy)
conv_v = convection_v(u, v, grid.dx, grid.dy)

print("u shape:", u.shape)
print("v shape:", v.shape)

print("\nHorizontal convection shape:", conv_u.shape)
print("Vertical convection shape:", conv_v.shape)

print("\nHorizontal convection:")
print(conv_u)

print("\nVertical convection:")
print(conv_v)

print("\nExpected values: 0.0")
print("Maximum horizontal magnitude:", np.max(np.abs(conv_u)))
print("Maximum vertical magnitude:", np.max(np.abs(conv_v)))
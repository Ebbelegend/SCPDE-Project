
from grid import MACGrid

# Create a small 4 x 3 grid
grid = MACGrid(L=1.0, H=1.0, Nx=4, Ny=3)

u, v, p = grid.create_fields()

print("Grid spacing:")
print("dx:", grid.dx)
print("dy:", grid.dy)

print("\nArray dimensions:")
print("Pressure:", p.shape)
print("Horizontal velocity:", u.shape)
print("Vertical velocity:", v.shape)

print("\nCoordinate dimensions:")
print("Pressure x coordinates:", grid.xc)
print("Pressure y coordinates:", grid.yc)

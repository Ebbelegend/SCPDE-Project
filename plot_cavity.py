
import numpy as np
import matplotlib.pyplot as plt

# Load simulation results
data = np.load("results/cavity_20x20.npz")

u = data["u"]
v = data["v"]
x = data["x"]
y = data["y"]

# Interpolate MAC velocities to cell centres
u_center = 0.5 * (u[:, :-1] + u[:, 1:])
v_center = 0.5 * (v[:-1, :] + v[1:, :])

# Create coordinate mesh
X, Y = np.meshgrid(x, y)

# Calculate velocity magnitude
speed = np.sqrt(u_center**2 + v_center**2)

# Figure 1: Streamlines
plt.figure(figsize=(7, 6))
plt.streamplot(X, Y, u_center, v_center, density=1.5)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Lid-driven cavity streamlines (20 x 20)")
plt.axis("equal")
plt.tight_layout()
plt.savefig("results/cavity_20x20_streamlines.png", dpi=300)
plt.show()

# Figure 2: Velocity arrows over speed magnitude
plt.figure(figsize=(7, 6))
plt.contourf(X, Y, speed, levels=20)
plt.colorbar(label="Velocity magnitude")
plt.quiver(X, Y, u_center, v_center)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Velocity field and speed (20 x 20)")
plt.axis("equal")
plt.tight_layout()
plt.savefig("results/cavity_20x20_velocity.png", dpi=300)
plt.show()

print("Both cavity figures saved in the results folder.")

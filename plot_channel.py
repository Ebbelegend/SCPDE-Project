
import os
import numpy as np
import matplotlib.pyplot as plt


os.makedirs("results", exist_ok=True)


def plot_channel(filename, label):
    data = np.load(filename)

    u = data["u"]
    v = data["v"]
    x = data["x"]
    y = data["y"]

    # Convert MAC-grid velocities to cell-centred velocities.
    u_center = 0.5 * (u[:, :-1] + u[:, 1:])
    v_center = 0.5 * (v[:-1, :] + v[1:, :])

    X, Y = np.meshgrid(x, y)
    speed = np.sqrt(u_center**2 + v_center**2)

    # 1. Streamlines over the velocity magnitude.
    plt.figure(figsize=(12, 4))
    contour = plt.contourf(X, Y, speed, levels=30, cmap="viridis")
    plt.colorbar(contour, label="Velocity magnitude")
    plt.streamplot(x, y, u_center, v_center, color="white", density=1.5)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"Channel flow streamlines ({label})")
    plt.tight_layout()
    plt.savefig(f"results/channel_{label}_streamlines.png", dpi=300)
    plt.close()

    # 2. Velocity arrows over the velocity magnitude.
    plt.figure(figsize=(12, 4))
    contour = plt.contourf(X, Y, speed, levels=30, cmap="viridis")
    plt.colorbar(contour, label="Velocity magnitude")
    plt.quiver(X, Y, u_center, v_center, color="white")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"Channel flow velocity field ({label})")
    plt.tight_layout()
    plt.savefig(f"results/channel_{label}_velocity.png", dpi=300)
    plt.close()

    # Return the numerical profile at the middle of the channel.
    middle_index = u.shape[1] // 2
    return y, u[:, middle_index]


# Generate plots for both grid resolutions.
y_coarse, u_coarse = plot_channel(
    "results/channel_20x10.npz", "20x10"
)

y_fine, u_fine = plot_channel(
    "results/channel_40x20.npz", "40x20"
)

# 3. Compare the numerical profiles with the analytical solution.
y_exact = np.linspace(0, 1, 200)
u_exact = 4 * y_exact * (1 - y_exact)

plt.figure(figsize=(7, 5))
plt.plot(u_exact, y_exact, "k--", label="Analytical Poiseuille profile")
plt.plot(u_coarse, y_coarse, "o-", label="20 x 10 grid")
plt.plot(u_fine, y_fine, "s-", label="40 x 20 grid")

plt.xlabel("Horizontal velocity u")
plt.ylabel("Vertical position y")
plt.title("Channel velocity profile at the middle of the domain")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("results/channel_profiles.png", dpi=300)
plt.close()

print("All channel plots saved in the results folder.")

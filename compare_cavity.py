
import numpy as np
import matplotlib.pyplot as plt

def load_cavity(filename):
    data = np.load(filename)

    u = data["u"]
    v = data["v"]
    x = data["x"]
    y = data["y"]

    Nx = len(x)
    Ny = len(y)

    # u(0.5, y): horizontal velocity at x = 0.5
    u_centerline = u[:, Nx // 2]

    # v(x, 0.5): vertical velocity at y = 0.5
    v_centerline = v[Ny // 2, :]

    return x, y, u_centerline, v_centerline


# Load both grid resolutions
x10, y10, u10, v10 = load_cavity(
    "results/cavity_10x10.npz"
)

x20, y20, u20, v20 = load_cavity(
    "results/cavity_20x20.npz"
)

# Figure 1: Horizontal velocity along vertical centreline
plt.figure(figsize=(7, 6))

plt.plot(u10, y10, "o-", label="10 x 10")
plt.plot(u20, y20, "s-", label="20 x 20")

plt.xlabel("u(0.5, y)")
plt.ylabel("y")
plt.title("Horizontal velocity along vertical centreline")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("results/cavity_centreline_u.png", dpi=300)
plt.show()

# Figure 2: Vertical velocity along horizontal centreline
plt.figure(figsize=(7, 6))

plt.plot(x10, v10, "o-", label="10 x 10")
plt.plot(x20, v20, "s-", label="20 x 20")

plt.xlabel("x")
plt.ylabel("v(x, 0.5)")
plt.title("Vertical velocity along horizontal centreline")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("results/cavity_centreline_v.png", dpi=300)
plt.show()

print("Centreline comparisons saved.")

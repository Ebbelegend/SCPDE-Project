
import numpy as np
import matplotlib.pyplot as plt
from operators import divergence

L = 4.0
H = 1.0
Umax = 1.0
rho = 1.0
nu = 0.01

files = [
    "results/channel_20x10.npz",
    "results/channel_40x20.npz"
]

results = []

for filename in files:
    data = np.load(filename)

    u = data["u"]
    v = data["v"]
    p = data["p"]
    x = data["x"]
    y = data["y"]
    dx = float(data["dx"])
    dy = float(data["dy"])
    Nx = len(x)
    Ny = len(y)

    # Analytical solutions
    u_exact = 4 * Umax * y * (1 - y / H) / H
    p_exact = (
        8 * rho * nu * Umax / H**2
    ) * (L - x)

    # Compare horizontal velocity at channel midpoint
    mid = Nx // 2
    u_mid = u[:, mid]

    velocity_error = u_mid - u_exact
    velocity_rmse = np.sqrt(np.mean(velocity_error**2))
    velocity_max_error = np.max(np.abs(velocity_error))

    # Compare pressure throughout the channel
    pressure_error = p - p_exact[None, :]
    pressure_rmse = np.sqrt(np.mean(pressure_error**2))
    pressure_max_error = np.max(np.abs(pressure_error))

    # Vertical velocity
    max_v = np.max(np.abs(v))

    # Mass conservation
    qin = np.sum(u[:, 0]) * dy
    qout = np.sum(u[:, -1]) * dy

    # Divergence
    div = divergence(u, v, dx, dy)
    max_div = np.max(np.abs(div))

    # Interpolate velocities to cell centres
    uc = 0.5 * (u[:, :-1] + u[:, 1:])
    vc = 0.5 * (v[:-1, :] + v[1:, :])
    speed = np.sqrt(uc**2 + vc**2)

    results.append({
        "name": filename,
        "x": x,
        "y": y,
        "u": u,
        "v": v,
        "p": p,
        "uc": uc,
        "vc": vc,
        "speed": speed,
        "u_exact": u_exact,
        "p_exact": p_exact,
        "velocity_rmse": velocity_rmse,
        "velocity_max_error": velocity_max_error,
        "pressure_rmse": pressure_rmse,
        "pressure_max_error": pressure_max_error,
        "max_v": max_v,
        "qin": qin,
        "qout": qout,
        "flux_difference": abs(qin - qout),
        "max_div": max_div
    })

    print(f"\n========== {filename} ==========")
    print(f"Grid: {Nx} x {Ny}")
    print(f"Time step: {data['dt']}")
    print(f"Simulation time: {float(data['dt']) * int(data['steps'])}")
    print(f"Inlet flux: {qin:.8f}")
    print(f"Outlet flux: {qout:.8f}")
    print(f"Flux difference: {abs(qin-qout):.8e}")
    print(f"Maximum divergence: {max_div:.8e}")
    print(f"Maximum vertical velocity: {max_v:.8e}")
    print(f"Velocity RMSE at midpoint: {velocity_rmse:.8e}")
    print(f"Velocity maximum error: {velocity_max_error:.8e}")
    print(f"Pressure RMSE: {pressure_rmse:.8e}")
    print(f"Pressure maximum error: {pressure_max_error:.8e}")

# Plot 1: Horizontal velocity profile at channel midpoint
plt.figure()
for r in results:
    plt.plot(
        r["u"][:, len(r["x"]) // 2],
        r["y"],
        marker="o",
        label=r["name"].split("/")[-1]
    )

plt.plot(
    4 * Umax * results[0]["y"] * (1 - results[0]["y"] / H) / H,
    results[0]["y"],
    "--",
    label="Analytical solution (20x10)"
)
plt.xlabel("Horizontal velocity u")
plt.ylabel("Height y")
plt.title("Channel velocity profile at midpoint")
plt.legend()
plt.grid()
plt.savefig("results/channel_velocity_comparison.png", dpi=300)

# Plot 2: Pressure along channel centreline
plt.figure()
for r in results:
    plt.plot(r["x"], r["p"][len(r["y"]) // 2, :],
             marker="o", label=r["name"].split("/")[-1])
    plt.plot(r["x"], r["p_exact"], "--",
             label="Analytical " + r["name"].split("/")[-1])

plt.xlabel("Position x")
plt.ylabel("Pressure p")
plt.title("Pressure distribution along channel")
plt.legend()
plt.grid()
plt.savefig("results/channel_pressure_comparison.png", dpi=300)

# Plot 3: Velocity magnitude and streamlines for fine grid

# Use the fine grid for both plots
r = results[-1]

# Plot 3: Streamlines
plt.figure()
plt.streamplot(
    r["x"], r["y"],
    r["uc"], r["vc"],
    density=1.2
)
plt.xlabel("Position x")
plt.ylabel("Height y")
plt.title("Channel flow streamlines (40x20)")
plt.xlim(0, L)
plt.ylim(0, H)
plt.grid()
plt.savefig("results/channel_streamlines.png", dpi=300)

# Plot 4: Velocity arrows over speed contour
plt.figure()

contour = plt.contourf(
    r["x"], r["y"],
    r["speed"],
    levels=20
)
plt.colorbar(contour, label="Velocity magnitude")

plt.quiver(
    r["x"], r["y"],
    r["uc"], r["vc"],
    color="black"
)

plt.xlabel("Position x")
plt.ylabel("Height y")
plt.title("Channel velocity vectors (40x20)")
plt.xlim(0, L)
plt.ylim(0, H)
plt.savefig("results/channel_velocity_arrows.png", dpi=300)


# Cross-section comparisons at x = 1, 2 and 3
for x_section in [1.0, 2.0, 3.0]:

    plt.figure()

    for r in results:
        Nx = len(r["x"])
        dx = L / Nx

        # Horizontal velocity is stored at vertical cell faces
        x_faces = np.linspace(0, L, Nx + 1)

        # Find the velocity column closest to the requested x
        i = np.argmin(np.abs(x_faces - x_section))

        plt.plot(
            r["u"][:, i],
            r["y"],
            marker="o",
            label=r["name"].split("/")[-1]
        )

    # Analytical Poiseuille profile
    y_fine = np.linspace(0, H, 200)
    u_exact = 4 * Umax * y_fine / H * (1 - y_fine / H)

    plt.plot(
        u_exact,
        y_fine,
        "--",
        label="Analytical solution"
    )

    plt.xlabel("Horizontal velocity u")
    plt.ylabel("Height y")
    plt.title(f"Velocity profile at x = {x_section}")
    plt.legend()
    plt.grid()

    plt.savefig(
        f"results/channel_cross_section_x{x_section:.0f}.png",
        dpi=300
    )

plt.show()


plt.show()

print("\nAll plots saved in the results folder.")


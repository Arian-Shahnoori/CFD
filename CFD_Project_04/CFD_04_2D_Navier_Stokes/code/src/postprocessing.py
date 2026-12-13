
import numpy as np
import matplotlib.pyplot as plt

from src.diagnostics import duct_velocity_profile


# Variable indices
P = 0
U = 1
V = 2


plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 16,
    "image.cmap": "plasma"
})


# =========================================================
# Flow field visualization
# =========================================================

def plot_flow_fields(grid, state, title="Flow field"):

    x = grid.x[1:-1]
    y = grid.y[1:-1]

    X, Y = np.meshgrid(x, y)

    p = state[1:-1, 1:-1, P].T
    u = state[1:-1, 1:-1, U].T
    v = state[1:-1, 1:-1, V].T

    velocity = np.sqrt(u**2 + v**2)

    fig, axes = plt.subplots(
        2, 2,
        figsize=(10, 8),
        constrained_layout=True
    )

    fig.suptitle(title, fontsize=15, fontweight="bold")

    # Pressure
    ax = axes[0, 0]

    contour = ax.contourf(
        X, Y, p,
        levels=40,
        cmap="coolwarm"
    )

    fig.colorbar(contour, ax=ax, label="Pressure")
    ax.set_title("Pressure distribution")

    # Horizontal velocity
    ax = axes[0, 1]

    contour = ax.contourf(
        X, Y, u,
        levels=40,
        cmap="RdBu_r"
    )

    fig.colorbar(contour, ax=ax, label="u-velocity")
    ax.set_title("Horizontal velocity")

    # Vertical velocity
    ax = axes[1, 0]

    contour = ax.contourf(
        X, Y, v,
        levels=40,
        cmap="RdBu_r"
    )

    fig.colorbar(contour, ax=ax, label="v-velocity")
    ax.set_title("Vertical velocity")

    # Velocity magnitude and streamlines
    ax = axes[1, 1]

    contour = ax.contourf(
        X, Y, velocity,
        levels=60,
        cmap="viridis"
    )

    fig.colorbar(contour, ax=ax, label="Velocity magnitude")

    ax.streamplot(
        x, y,
        u, v,
        color="white",
        density=2,
        linewidth=0.8,
        arrowsize=0.9
    )

    # Crop to region with significant velocity
    threshold = 1e-3 * np.max(velocity)
    mask = velocity > threshold

    if np.any(mask):
        rows, cols = np.where(mask)
        ax.set_xlim(x[cols.min()], x[cols.max()])
        ax.set_ylim(y[rows.min()], y[rows.max()])

    ax.set_title("Velocity magnitude and streamlines")

    # Common axis formatting
    for ax in axes.flat:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)

    plt.show()


# =========================================================
# Flow field and residual history in one figure
# =========================================================

def plot_flow_and_residuals(
    grid,
    state,
    history,
    title="Flow field and residual convergence",
    save_path=None
):

    x = grid.x[1:-1]
    y = grid.y[1:-1]

    u = state[1:-1, 1:-1, U].T
    v = state[1:-1, 1:-1, V].T

    velocity = np.sqrt(u**2 + v**2)
    X, Y = np.meshgrid(x, y)

    iterations = np.asarray(history["iteration"])
    residuals = np.asarray(history["rhs"])

    fig, (ax_flow, ax_res) = plt.subplots(
        1, 2,
        figsize=(13, 8),
        gridspec_kw={"width_ratios": [1, 1.2]}
    )

    fig.suptitle(title, fontsize=16, fontweight="bold")

    # -----------------------------------------------------
    # Flow field
    # -----------------------------------------------------

    contour = ax_flow.contourf(
        X, Y, velocity,
        levels=60,
        cmap="plasma"
    )

    fig.colorbar(
        contour,
        ax=ax_flow,
        label="Velocity magnitude",
        shrink=0.85
    )

    ax_flow.streamplot(
        x, y,
        u, v,
        color="white",
        density=2.0,
        linewidth=0.8,
        arrowsize=0.9
    )

    # Crop to region with significant velocity
    threshold = 1e-3 * np.max(velocity)
    mask = velocity > threshold

    if np.any(mask):
        rows, cols = np.where(mask)
        ax_flow.set_xlim(x[cols.min()], x[cols.max()])
        ax_flow.set_ylim(y[rows.min()], y[rows.max()])

    ax_flow.set_xlabel("x")
    ax_flow.set_ylabel("y")
    ax_flow.set_title("Velocity magnitude and streamlines")
    ax_flow.set_aspect("equal")

    # -----------------------------------------------------
    # RHS residual norm history
    # -----------------------------------------------------

    labels = [
        r"$||R_p||_2$",
        r"$||R_u||_2$",
        r"$||R_v||_2$"
    ]

    for k, label in enumerate(labels):

        ax_res.semilogy(
            iterations,
            np.maximum(residuals[k], np.finfo(float).tiny),
            label=label
        )

    ax_res.set_xlabel("Iteration")
    ax_res.set_ylabel("RHS residual norm")
    ax_res.set_title("Residual convergence")

    ax_res.grid(True, which="both", linestyle="--", alpha=0.4)
    ax_res.legend()

    # -----------------------------------------------------
    # Figure settings
    # -----------------------------------------------------

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()

    return fig


# =========================================================
# Convergence history
# =========================================================

def plot_convergence_history(
    iterations,
    pressure_norm,
    u_norm,
    v_norm,
    title="Convergence history",
    quantity="correction"
):

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.semilogy(iterations, pressure_norm, label="Pressure")
    ax.semilogy(iterations, u_norm, label="u-velocity")
    ax.semilogy(iterations, v_norm, label="v-velocity")

    ax.set_xlabel("Iteration")
    ax.set_ylabel(f"L2 norm ({quantity})")
    ax.set_title(title)

    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    plt.show()


# =========================================================
# Duct velocity profile
# =========================================================

def plot_duct_profile(grid, state, x=7.0, title="Duct velocity profile"):

    y, u_numerical = duct_velocity_profile(grid, state, x)

    y_exact = np.linspace(0, grid.height, 400)

    eta = y_exact / grid.height
    u_exact = 6 * eta * (1 - eta)

    fig, ax = plt.subplots(figsize=(6, 7))

    ax.plot(
        u_numerical, y,
        "o-",
        markersize=4,
        linewidth=1.5,
        label="Numerical"
    )

    ax.plot(
        u_exact, y_exact,
        "--",
        linewidth=2,
        label="Analytical"
    )

    ax.set_xlabel("u-velocity")
    ax.set_ylabel("y")
    ax.set_title(f"{title} (x = {x})")

    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    plt.show()


# =========================================================
# Duct profile comparison for different grids
# =========================================================

def compare_duct_profiles(grids, states, labels, x=7.0):

    fig, ax = plt.subplots(figsize=(7, 7))

    for grid, state, label in zip(grids, states, labels):

        y, u = duct_velocity_profile(grid, state, x)

        ax.plot(
            u, y,
            marker="o",
            markersize=3,
            linewidth=1.3,
            label=label
        )

    height = grids[0].height

    y_exact = np.linspace(0, height, 400)
    eta = y_exact / height
    u_exact = 6 * eta * (1 - eta)

    ax.plot(
        u_exact, y_exact,
        "k--",
        linewidth=2,
        label="Analytical"
    )

    ax.set_xlabel("u-velocity")
    ax.set_ylabel("y")
    ax.set_title(f"Duct velocity profiles at x = {x}")

    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    plt.show()


# =========================================================
# Velocity magnitude contour
# =========================================================

def plot_velocity_magnitude(grid, state, title="Velocity magnitude"):

    x = grid.x[1:-1]
    y = grid.y[1:-1]

    X, Y = np.meshgrid(x, y)

    u = state[1:-1, 1:-1, U].T
    v = state[1:-1, 1:-1, V].T

    velocity = np.sqrt(u**2 + v**2)

    fig, ax = plt.subplots(figsize=(11, 5))

    contour = ax.contourf(
        X, Y, velocity,
        levels=40,
        cmap="viridis"
    )

    fig.colorbar(contour, ax=ax, label="Velocity magnitude")

    ax.streamplot(
        x, y, u, v,
        color="white",
        density=1.3,
        linewidth=0.8
    )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    ax.set_aspect("equal")

    plt.tight_layout()
    plt.show()


# =========================================================
# Grid convergence and observed order
# =========================================================

def plot_grid_convergence(
    grid_spacing,
    errors,
    title="Grid convergence"
):

    grid_spacing = np.asarray(grid_spacing)
    errors = np.asarray(errors)

    # Power-law fit: error = C * h^order
    order, intercept = np.polyfit(
        np.log(grid_spacing),
        np.log(errors),
        1
    )

    h_fit = np.geomspace(
        grid_spacing.min(),
        grid_spacing.max(),
        200
    )

    error_fit = np.exp(intercept) * h_fit**order

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.loglog(
        grid_spacing,
        errors,
        "o",
        markersize=7,
        label="Numerical error"
    )

    ax.loglog(
        h_fit,
        error_fit,
        "--",
        linewidth=2,
        label=f"Power-law fit (order = {order:.3f})"
    )

    ax.set_xlabel("Grid spacing")
    ax.set_ylabel("L2 error")
    ax.set_title(title)

    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    plt.show()

    return order

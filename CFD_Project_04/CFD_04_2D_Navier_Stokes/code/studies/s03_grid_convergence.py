
import json
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.config import SimulationConfig
from src.grid import Grid
from src.simulation import solve_flow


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

P, U, V = 0, 1, 2

# Results directory
RESULTS_DIR = Path("results/grid_convergence")


def run_case(n, utop=1.0):
    config = SimulationConfig(
        problem="cavity",
        nx=n,
        ny=n,
        width=1.0,
        height=1.0,
        Re=100.0,
        beta=1.0,
        A=0.3,
        dt=0.005,
        w=1.3,
        tolerance=1.0e-6,
        uwall=utop
    )

    grid = Grid(n, n, config.width, config.height)
    state = np.zeros((n + 2, n + 2, 3))

    method = "RK4"
    max_iterations = 100000

    state, iterations, converged, history, cpu_time = solve_flow(
        grid,
        state,
        config,
        method=method,
        max_iterations=max_iterations,
        report_interval=100
    )

    print(
        f"Grid: {n}x{n} | "
        f"Iterations: {iterations} | "
        f"Converged: {converged} | "
        f"Time: {cpu_time:.3f} s"
    )

    return grid, state, config, iterations, converged, history, cpu_time


def get_mid_height_profile(grid, state):
    x = grid.x[1:-1]
    y = grid.y[1:-1]
    u = state[1:-1, 1:-1, U]

    y_mid = 0.5 * grid.height
    u_mid = np.array([np.interp(y_mid, y, u_i) for u_i in u])

    return x, u_mid


def relative_l2_difference(x_coarse, u_coarse, x_fine, u_fine):
    u_fine_interp = np.interp(x_coarse, x_fine, u_fine)

    denominator = np.linalg.norm(u_fine_interp)

    if denominator == 0:
        return np.nan

    return np.linalg.norm(u_coarse - u_fine_interp) / denominator


def save_grid_results(
    n, grid, state, config, profile,
    iterations, converged, history, cpu_time
):
    x_profile, u_profile = profile

    # Convert history to arrays
    history_arrays = {
        "iteration": np.asarray(history["iteration"]),
        "update": np.asarray(history["update"]),
        "rhs": np.asarray(history["rhs"])
    }

    # Save all results in one compressed NPZ file
    np.savez_compressed(
        RESULTS_DIR / f"grid_{n}x{n}.npz",

        # Numerical solution
        state=state,

        # Grid coordinates
        x=grid.x,
        y=grid.y,

        # Mid-height velocity profile
        x_profile=x_profile,
        u_profile=u_profile,

        # Simulation information
        config=json.dumps(vars(config)),
        iterations=iterations,
        converged=converged,
        cpu_time=cpu_time,

        # Convergence history
        **history_arrays
    )


def save_summary(summary):
    csv_path = RESULTS_DIR / "summary.csv"

    fieldnames = [
        "grid_size",
        "iterations",
        "converged",
        "cpu_time",
        "relative_l2_difference"
    ]

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary)

    print(f"\nSummary saved to: {csv_path}")


def run_grid_convergence():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    grid_sizes = [10, 20, 40]

    profiles = {}
    summary = []

    # --------------------------------------------------
    # Run simulations and save individual grid results
    # --------------------------------------------------

    for n in grid_sizes:

        grid, state, config, iterations, converged, history, cpu_time = run_case(n)

        profile = get_mid_height_profile(grid, state)
        profiles[n] = profile

        save_grid_results(
            n, grid, state, config, profile,
            iterations, converged, history, cpu_time
        )

        summary.append({
            "grid_size": n,
            "iterations": iterations,
            "converged": converged,
            "cpu_time": cpu_time,
            "relative_l2_difference": np.nan
        })

    # --------------------------------------------------
    # Plot mid-height velocity profiles
    # --------------------------------------------------

    plt.figure(figsize=(8, 5))

    for n in grid_sizes:
        x, u_mid = profiles[n]
        plt.plot(
            x, u_mid,
            marker="o",
            markersize=3,
            label=f"{n}x{n}"
        )

    plt.xlabel("x")
    plt.ylabel("u(x, y=0.5)")
    plt.title("Grid Convergence: Mid-Height Velocity Profile")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "velocity_profiles.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.savefig(
            RESULTS_DIR / "velocity_profiles.pdf",
            dpi=300,
            bbox_inches="tight"
        )

    # --------------------------------------------------
    # Calculate relative L2 differences
    # --------------------------------------------------

    errors = []

    print("\nRelative L2 differences between successive grids:")
    print("-----------------------------------------------")

    for i, (n_coarse, n_fine) in enumerate(
        zip(grid_sizes[:-1], grid_sizes[1:])
    ):

        x_coarse, u_coarse = profiles[n_coarse]
        x_fine, u_fine = profiles[n_fine]

        error = relative_l2_difference(
            x_coarse, u_coarse,
            x_fine, u_fine
        )

        errors.append(error)

        summary[i + 1]["relative_l2_difference"] = error

        print(
            f"{n_coarse}x{n_coarse} vs "
            f"{n_fine}x{n_fine}: {error:.6e}"
        )

    # --------------------------------------------------
    # Plot grid differences and observed order
    # --------------------------------------------------

    D12, D23 = errors

    h1 = 1.0 / grid_sizes[0]
    h2 = 1.0 / grid_sizes[1]

    # Observed spatial order
    p_obs = np.log(D12 / D23) / np.log(h1 / h2)

    # Arrange data in ascending order of grid spacing
    h_plot = np.array([h2, h1])
    D_plot = np.array([D23, D12])

    fig, ax = plt.subplots(figsize=(7, 5))

    # Log-log convergence plot
    ax.loglog(
        h_plot,
        D_plot,
        marker="o",
        markersize=8,
        linewidth=2,
        color="tab:blue",
        label=f"Successive-grid differences (p = {p_obs:.3f})"
    )

    # Display the equation inside the plot
    equation = (
        rf"$p_{{obs}} = "
        rf"\frac{{\ln(D_{{12}}/D_{{23}})}}{{\ln 2}}$"
        "\n"
        rf"$p_{{obs}} = {p_obs:.4f}$"
    )

    ax.text(
        0.05,
        0.95,
        equation,
        transform=ax.transAxes,
        fontsize=13,
        ha="left",
        va="top",
        bbox=dict(
            facecolor="white",
            edgecolor="gray",
            alpha=0.9,
            boxstyle="round,pad=0.5"
        )
    )

    ax.set_xlabel("Grid spacing, h")
    ax.set_ylabel("Difference between successive solutions, D")
    ax.set_title("Grid Convergence")

    ax.set_xticks(h_plot)
    ax.set_xticklabels([f"{h:.3f}" for h in h_plot])

    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "grid_differences.png",
        dpi=300,
        bbox_inches="tight"
    )
    fig.savefig(
            RESULTS_DIR / "grid_differences.pdf",
            dpi=300,
            bbox_inches="tight"
        )

    print(f"\nObserved spatial order of convergence: p = {p_obs:.6f}")
    # --------------------------------------------------
    # Save summary CSV
    # --------------------------------------------------

    save_summary(summary)

    plt.show()

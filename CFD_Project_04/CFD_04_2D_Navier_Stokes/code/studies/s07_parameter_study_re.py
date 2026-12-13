
import json
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.config import SimulationConfig
from src.grid import Grid
from src.simulation import solve_flow
from src.rhs import calculate_rhs


P, U, V = 0, 1, 2

RESULTS_DIR = Path("results/s07_reynolds_number")

RE_VALUES = [50, 100, 200, 400]

METHOD = "RK4"
MAX_ITERATIONS = 100000
REPORT_INTERVAL = 100


plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "legend.fontsize": 10
})


# =========================================================
# Create simulation configuration
# =========================================================

def create_config(Re):

    return SimulationConfig(
        problem="cavity",
        nx=40,
        ny=40,
        width=1.0,
        height=1.0,
        Re=Re,
        beta=1.0,
        A=0.3,
        dt=0.005,
        w=1.0,
        tolerance=1e-6,
        uwall=1.0
    )


# =========================================================
# Initial condition
# =========================================================

def initial_condition(grid):

    return np.zeros(
        (grid.nx + 2, grid.ny + 2, 3)
    )


# =========================================================
# Calculate final residuals
# =========================================================

def calculate_final_residuals(grid, state, config):

    rhs = calculate_rhs(grid, state, config)

    rhs_interior = rhs[1:-1, 1:-1, :]

    residual_p = np.sqrt(
        np.mean(rhs_interior[:, :, P]**2)
    )

    residual_u = np.sqrt(
        np.mean(rhs_interior[:, :, U]**2)
    )

    residual_v = np.sqrt(
        np.mean(rhs_interior[:, :, V]**2)
    )

    residual_total = np.sqrt(
        np.mean(rhs_interior**2)
    )

    return {
        "residual_total": residual_total,
        "residual_p": residual_p,
        "residual_u": residual_u,
        "residual_v": residual_v
    }


# =========================================================
# Run one Reynolds number case
# =========================================================

def run_case(Re):

    config = create_config(Re)

    grid = Grid(
        config.nx,
        config.ny,
        config.width,
        config.height
    )

    state = initial_condition(grid)

    print("\n" + "=" * 60)
    print(f"Running RK4: Re = {Re}")
    print("=" * 60)

    state, iterations, converged, history, cpu_time = solve_flow(
        grid,
        state,
        config,
        method=METHOD,
        max_iterations=MAX_ITERATIONS,
        report_interval=REPORT_INTERVAL
    )

    residuals = calculate_final_residuals(
        grid,
        state,
        config
    )

    print(f"Iterations: {iterations}")
    print(f"Converged: {converged}")
    print(f"CPU time: {cpu_time:.4f} s")
    print(
        f"Final residual: "
        f"{residuals['residual_total']:.6e}"
    )

    # Save individual solution
    save_case(
        Re,
        grid,
        state,
        config,
        iterations,
        converged,
        history,
        cpu_time,
        residuals
    )

    return {
        "Re": Re,
        "grid": grid,
        "state": state,
        "iterations": iterations,
        "converged": converged,
        "cpu_time": cpu_time,
        **residuals
    }


# =========================================================
# Save individual case
# =========================================================

def save_case(
    Re,
    grid,
    state,
    config,
    iterations,
    converged,
    history,
    cpu_time,
    residuals
):

    np.savez_compressed(
        RESULTS_DIR / f"solution_Re_{Re}.npz",

        state=state,
        x=grid.x,
        y=grid.y,

        config=json.dumps(vars(config)),

        iterations=iterations,
        converged=converged,
        cpu_time=cpu_time,

        residual_total=residuals["residual_total"],
        residual_p=residuals["residual_p"],
        residual_u=residuals["residual_u"],
        residual_v=residuals["residual_v"],

        history_iteration=np.asarray(history["iteration"]),
        history_update=np.asarray(history["update"]),
        history_rhs=np.asarray(history["rhs"])
    )


# =========================================================
# Save summary CSV
# =========================================================

def save_summary(results):

    csv_path = RESULTS_DIR / "summary.csv"

    fieldnames = [
        "Re",
        "iterations",
        "converged",
        "cpu_time",
        "residual_total",
        "residual_p",
        "residual_u",
        "residual_v"
    ]

    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for result in results:

            writer.writerow({
                key: result[key]
                for key in fieldnames
            })

    print(f"\nSummary saved to: {csv_path}")


# =========================================================
# Print summary table
# =========================================================

def print_summary(results):

    print("\n" + "=" * 105)
    print("              REYNOLDS NUMBER PARAMETER STUDY")
    print("=" * 105)

    print(
        "Grid: 40x40 | Domain: 1x1 | "
        "dt: 0.05 | uwall: 1.0 | "
        "Solver: RK4 | Tolerance: 1e-6"
    )

    print("-" * 105)

    print(
        f"{'Re':<8}"
        f"{'Iterations':>12}"
        f"{'CPU (s)':>12}"
        f"{'Total residual':>18}"
        f"{'Pressure':>16}"
        f"{'u residual':>15}"
        f"{'v residual':>15}"
        f"{'Converged':>12}"
    )

    print("-" * 105)

    for result in results:

        print(
            f"{result['Re']:<8}"
            f"{result['iterations']:>12}"
            f"{result['cpu_time']:>12.3f}"
            f"{result['residual_total']:>18.3e}"
            f"{result['residual_p']:>16.3e}"
            f"{result['residual_u']:>15.3e}"
            f"{result['residual_v']:>15.3e}"
            f"{str(result['converged']):>12}"
        )

    print("=" * 105)


# =========================================================
# Plot velocity magnitude contours and streamlines
# =========================================================

def plot_flow_fields(results):

    # -----------------------------------------------------
    # Calculate velocity magnitude for every case
    # -----------------------------------------------------

    fields = []

    for result in results:

        grid = result["grid"]
        state = result["state"]

        x = grid.x[1:-1]
        y = grid.y[1:-1]

        u = state[1:-1, 1:-1, U].T
        v = state[1:-1, 1:-1, V].T

        velocity = np.sqrt(u**2 + v**2)

        fields.append({
            "Re": result["Re"],
            "x": x,
            "y": y,
            "u": u,
            "v": v,
            "velocity": velocity
        })

    # -----------------------------------------------------
    # Common contour levels for all Reynolds numbers
    # -----------------------------------------------------

    vmax = max(
        np.max(field["velocity"])
        for field in fields
    )

    levels = np.linspace(0.0, vmax, 61)

    # -----------------------------------------------------
    # Create 2x2 figure
    # -----------------------------------------------------

    fig, axes = plt.subplots(
        2, 2,
        figsize=(11, 10),
        sharex=True,
        sharey=True
    )

    axes = axes.ravel()

    for ax, field in zip(axes, fields):

        contour = ax.contourf(
            field["x"],
            field["y"],
            field["velocity"],
            levels=levels,
            cmap="viridis",
            extend="max"
        )

        # Streamlines with arrows
        ax.streamplot(
            field["x"],
            field["y"],
            field["u"],
            field["v"],
            color="white",
            density=2,
            linewidth=0.8,
            arrowsize=0.9
        )

        ax.set_title(f"Re = {field['Re']}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_aspect("equal")

        ax.grid(alpha=0.15)

    # -----------------------------------------------------
    # Shared colorbar
    # -----------------------------------------------------

    # Dedicated colorbar axis: [left, bottom, width, height]
    cbar_ax = fig.add_axes([0.87, 0.15, 0.02, 0.70])

    fig.colorbar(
        contour,
        cax=cbar_ax,
        label="Velocity magnitude"
    )

    fig.suptitle(
        "Effect of Reynolds Number on Lid-Driven Cavity Flow",
        fontsize=15,
        fontweight="bold"
    )

    fig.subplots_adjust(
        top=0.92,
        bottom=0.08,
        left=0.08,
        right=0.88,
        hspace=0.25,
        wspace=0.18
    )

    fig.savefig(
        RESULTS_DIR / "velocity_magnitude_streamlines.png",
        dpi=300,
        bbox_inches="tight"
    )
    fig.savefig(
            RESULTS_DIR / "velocity_magnitude_streamlines.pdf",
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()


# =========================================================
# Main execution
# =========================================================

def run_reynolds_number_study():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    # Run all Reynolds numbers
    for Re in RE_VALUES:

        result = run_case(Re)
        results.append(result)

    # Print and save numerical results
    print_summary(results)
    save_summary(results)

    # Generate the single 2x2 flow-field figure
    plot_flow_fields(results)


if __name__ == "__main__":
    run_reynolds_number_study()

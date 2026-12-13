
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

RESULTS_DIR = Path("results/s08_aspect_ratio")

# Aspect ratios H/W
ASPECT_RATIOS = [0.5, 1.0, 2.0, 4.0]

# Solver settings
METHOD = "RK4"
MAX_ITERATIONS = 100000
REPORT_INTERVAL = 100

# Geometry and mesh settings
WIDTH = 1.0
NX = 20

# Flow parameters
RE = 100.0
BETA = 1.0
A = 0.3
DT = 0.005
W = 1.0
TOLERANCE = 1e-6
UWALL = 1.0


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

def create_config(aspect_ratio):

    height = WIDTH * aspect_ratio

    # Maintain approximately square computational cells
    ny = int(round(NX * aspect_ratio))

    return SimulationConfig(
        problem="cavity",
        nx=NX,
        ny=ny,
        width=WIDTH,
        height=height,
        Re=RE,
        beta=BETA,
        A=A,
        dt=DT,
        w=W,
        tolerance=TOLERANCE,
        uwall=UWALL
    )


# =========================================================
# Initial condition
# =========================================================

def initial_condition(grid):

    # Initially stationary fluid with zero pressure
    return np.zeros(
        (grid.nx + 2, grid.ny + 2, 3)
    )


# =========================================================
# Calculate final residuals
# =========================================================

def calculate_final_residuals(grid, state, config):

    rhs = calculate_rhs(
        grid,
        state,
        config
    )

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
# Run one aspect-ratio case
# =========================================================

def run_case(aspect_ratio):

    config = create_config(aspect_ratio)

    grid = Grid(
        config.nx,
        config.ny,
        config.width,
        config.height
    )

    state = initial_condition(grid)

    print("\n" + "=" * 60)
    print(f"Running RK4: H/W = {aspect_ratio}")
    print(
        f"Grid: {config.nx} x {config.ny} | "
        f"Domain: {config.width} x {config.height}"
    )
    print("=" * 60)

    state, iterations, converged, history, cpu_time = solve_flow(
        grid,
        state,
        config,
        method=METHOD,
        max_iterations=MAX_ITERATIONS,
        report_interval=REPORT_INTERVAL
    )

    # Final residuals
    residuals = calculate_final_residuals(
        grid,
        state,
        config
    )

    # Maximum velocity magnitude
    u = state[1:-1, 1:-1, U]
    v = state[1:-1, 1:-1, V]

    velocity = np.sqrt(u**2 + v**2)
    max_velocity = np.max(velocity)

    print(f"Iterations: {iterations}")
    print(f"Converged: {converged}")
    print(f"CPU time: {cpu_time:.4f} s")
    print(f"Maximum velocity: {max_velocity:.6f}")
    print(
        f"Final residual: "
        f"{residuals['residual_total']:.6e}"
    )

    # Save individual solution
    save_case(
        aspect_ratio,
        grid,
        state,
        config,
        iterations,
        converged,
        history,
        cpu_time,
        residuals,
        max_velocity
    )

    return {
        "aspect_ratio": aspect_ratio,
        "grid": grid,
        "state": state,
        "iterations": iterations,
        "converged": converged,
        "cpu_time": cpu_time,
        "max_velocity": max_velocity,
        **residuals
    }


# =========================================================
# Save individual case
# =========================================================

def save_case(
    aspect_ratio,
    grid,
    state,
    config,
    iterations,
    converged,
    history,
    cpu_time,
    residuals,
    max_velocity
):

    filename = f"solution_AR_{aspect_ratio:g}.npz"

    np.savez_compressed(
        RESULTS_DIR / filename,

        # Numerical solution
        state=state,

        # Grid coordinates
        x=grid.x,
        y=grid.y,

        # Simulation configuration
        config=json.dumps(vars(config)),
        aspect_ratio=aspect_ratio,

        # Simulation information
        iterations=iterations,
        converged=converged,
        cpu_time=cpu_time,
        max_velocity=max_velocity,

        # Final residuals
        residual_total=residuals["residual_total"],
        residual_p=residuals["residual_p"],
        residual_u=residuals["residual_u"],
        residual_v=residuals["residual_v"],

        # Convergence history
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
        "aspect_ratio",
        "nx",
        "ny",
        "height",
        "iterations",
        "converged",
        "cpu_time",
        "max_velocity",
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

            grid = result["grid"]

            row = {
                "aspect_ratio": result["aspect_ratio"],
                "nx": grid.nx,
                "ny": grid.ny,
                "height": grid.height,
                "iterations": result["iterations"],
                "converged": result["converged"],
                "cpu_time": result["cpu_time"],
                "max_velocity": result["max_velocity"],
                "residual_total": result["residual_total"],
                "residual_p": result["residual_p"],
                "residual_u": result["residual_u"],
                "residual_v": result["residual_v"]
            }

            writer.writerow(row)

    print(f"\nSummary saved to: {csv_path}")


# =========================================================
# Print summary table
# =========================================================

def print_summary(results):

    print("\n" + "=" * 110)
    print("                 ASPECT RATIO PARAMETER STUDY")
    print("=" * 110)

    print(
        f"Width: {WIDTH} | Re: {RE} | "
        f"beta: {BETA} | A: {A} | "
        f"dt: {DT} | uwall: {UWALL} | "
        f"Solver: {METHOD} | Tolerance: {TOLERANCE}"
    )

    print("-" * 110)

    print(
        f"{'H/W':<8}"
        f"{'Grid':>12}"
        f"{'Iterations':>12}"
        f"{'CPU (s)':>12}"
        f"{'Max speed':>13}"
        f"{'Residual':>16}"
        f"{'Converged':>12}"
    )

    print("-" * 110)

    for result in results:

        grid = result["grid"]

        print(
            f"{result['aspect_ratio']:<8.2f}"
            f"{f'{grid.nx}x{grid.ny}':>12}"
            f"{result['iterations']:>12}"
            f"{result['cpu_time']:>12.3f}"
            f"{result['max_velocity']:>13.5f}"
            f"{result['residual_total']:>16.3e}"
            f"{str(result['converged']):>12}"
        )

    print("=" * 110)


# =========================================================
# Plot velocity magnitude contours and streamlines
# =========================================================

def plot_flow_fields(results):

    fields = []

    # -----------------------------------------------------
    # Calculate velocity magnitude for every case
    # -----------------------------------------------------

    for result in results:

        grid = result["grid"]
        state = result["state"]

        x = grid.x[1:-1]
        y = grid.y[1:-1]

        u = state[1:-1, 1:-1, U].T
        v = state[1:-1, 1:-1, V].T

        velocity = np.sqrt(u**2 + v**2)

        fields.append({
            "aspect_ratio": result["aspect_ratio"],
            "nx": grid.nx,
            "ny": grid.ny,
            "width": grid.width,
            "height": grid.height,
            "x": x,
            "y": y,
            "u": u,
            "v": v,
            "velocity": velocity
        })

    # -----------------------------------------------------
    # Common contour levels for all cases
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
        figsize=(12, 12)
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

        ax.set_title(
            f"H/W = {field['aspect_ratio']:g} "
            f"({field['nx']}x{field['ny']})"
        )

        ax.set_xlabel("x")
        ax.set_ylabel("y")

        ax.set_xlim(0, field["width"])
        ax.set_ylim(0, field["height"])

        # Preserve the physical geometry
        ax.set_aspect("equal")

        ax.grid(alpha=0.15)

    fig.suptitle(
        "Effect of Aspect Ratio on Lid-Driven Cavity Flow",
        fontsize=15,
        fontweight="bold"
    )

    # Leave space for a dedicated colorbar on the right
    fig.subplots_adjust(
        left=0.08,
        right=0.88,
        bottom=0.08,
        top=0.92,
        hspace=0.30,
        wspace=0.25
    )

    # Dedicated colorbar axis
    cbar_ax = fig.add_axes([
        0.9, 0.15, 0.02, 0.70
    ])

    fig.colorbar(
        contour,
        cax=cbar_ax,
        label="Velocity magnitude"
    )

    fig.savefig(
        RESULTS_DIR / "parameter_studies_aspect_ratio.png",
        dpi=300,
        bbox_inches="tight"
    )
    fig.savefig(
            RESULTS_DIR / "parameter_studies_aspect_ratio.pdf",
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()


# =========================================================
# Main execution
# =========================================================

def run_aspect_ratio_study():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    # Run all aspect ratios
    for aspect_ratio in ASPECT_RATIOS:

        result = run_case(aspect_ratio)
        results.append(result)

    # Print and save summary
    print_summary(results)
    save_summary(results)

    # Generate the single 2x2 flow-field figure
    plot_flow_fields(results)


if __name__ == "__main__":
    run_aspect_ratio_study()

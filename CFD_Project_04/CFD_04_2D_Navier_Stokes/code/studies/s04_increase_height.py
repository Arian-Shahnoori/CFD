
import json
import csv
from pathlib import Path

import numpy as np

from src.config import SimulationConfig
from src.grid import Grid
from src.simulation import solve_flow
from src.postprocessing import plot_flow_and_residuals


P, U, V = 0, 1, 2

RESULTS_DIR = Path("results/s04_tall_cavity")


def initial_condition(grid):
    """Initially stationary fluid with zero pressure."""
    return np.zeros((grid.nx + 2, grid.ny + 2, 3))


def create_config():

    return SimulationConfig(
        problem="cavity",
        nx=10,
        ny=30,
        width=1.0,
        height=3.0,
        Re=100,
        beta=1.0,
        A=0.3,
        dt=0.005,
        w=1.1,
        tolerance=1e-6,
        uwall=1.0
    )


def save_results(
    grid, state, config, iterations,
    converged, history, cpu_time
):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Save complete numerical solution and simulation information
    np.savez_compressed(
        RESULTS_DIR / "solution.npz",

        state=state,
        x=grid.x,
        y=grid.y,

        config=np.array(json.dumps(vars(config))),
        iterations=iterations,
        converged=converged,
        cpu_time=cpu_time,

        history_iteration=np.asarray(history["iteration"]),
        history_update=np.asarray(history["update"]),
        history_rhs=np.asarray(history["rhs"])
    )

    # Extract interior solution
    p = state[1:-1, 1:-1, P]
    u = state[1:-1, 1:-1, U]
    v = state[1:-1, 1:-1, V]

    speed = np.sqrt(u**2 + v**2)

    # Simulation summary
    summary = {
        **vars(config),
        "method": "RK4",
        "iterations": iterations,
        "converged": converged,
        "cpu_time": cpu_time,
        "dx": grid.dx,
        "dy": grid.dy,
        "max_speed": np.max(speed),
        "u_min": np.min(u),
        "u_max": np.max(u),
        "v_min": np.min(v),
        "v_max": np.max(v),
        "pressure_min": np.min(p),
        "pressure_max": np.max(p),
        "pressure_rms_fluctuation": np.sqrt(
            np.mean((p - np.mean(p))**2)
        )
    }

    # Save summary as CSV
    with open(RESULTS_DIR / "summary.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summary.keys())
        writer.writeheader()
        writer.writerow(summary)

    print(f"\nResults saved to: {RESULTS_DIR}")


def run_tall_cavity():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    config = create_config()

    grid = Grid(
        config.nx,
        config.ny,
        config.width,
        config.height
    )

    state = initial_condition(grid)

    # Run simulation
    state, iterations, converged, history, cpu_time = solve_flow(
        grid,
        state,
        config,
        method="RK4",
        max_iterations=100000,
        report_interval=100
    )

    # Save numerical results and summary
    save_results(
        grid, state, config,
        iterations, converged, history, cpu_time
    )

    # Plot flow field and residual history
    plot_flow_and_residuals(
        grid,
        state,
        history,
        title="Tall Cavity Flow (H/W = 3)",
        save_path=RESULTS_DIR / "flow_and_residuals.png"
    )
    plot_flow_and_residuals(
            grid,
            state,
            history,
            title="Tall Cavity Flow (H/W = 3)",
            save_path=RESULTS_DIR / "flow_and_residuals.pdf"
        )


if __name__ == "__main__":
    run_tall_cavity()

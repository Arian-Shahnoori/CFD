
import csv
from pathlib import Path

import numpy as np

from src.config import SimulationConfig
from src.grid import Grid
from src.simulation import solve_flow
from src.rhs import calculate_rhs


P, U, V = 0, 1, 2

RESULTS_DIR = Path("results/s06_solver_comparison")

METHODS = ["RK4", "APF", "DIRECT"]

MAX_ITERATIONS = 100000
REPORT_INTERVAL = 100


# =========================================================
# Initial condition
# =========================================================

def initial_condition(grid):

    # Initially stationary fluid with zero pressure
    return np.zeros((grid.nx + 2, grid.ny + 2, 3))


# =========================================================
# Simulation configuration
# =========================================================

def create_config():

    return SimulationConfig(
        problem="cavity",
        nx=20,
        ny=20,
        width=1.0,
        height=1.0,
        Re=100.0,
        beta=1.0,
        A=0.3,
        dt=0.01,
        w=1.0,
        tolerance=1e-6,
        uwall=1.0
    )


# =========================================================
# Calculate final residuals
# =========================================================

def calculate_final_residuals(grid, state, config):

    rhs = calculate_rhs(grid, state, config)

    # Only consider interior cells
    rhs_interior = rhs[1:-1, 1:-1, :]

    # RMS residual for each variable
    residual_p = np.sqrt(np.mean(rhs_interior[:, :, P]**2))
    residual_u = np.sqrt(np.mean(rhs_interior[:, :, U]**2))
    residual_v = np.sqrt(np.mean(rhs_interior[:, :, V]**2))

    # Combined RMS residual
    residual_total = np.sqrt(np.mean(rhs_interior**2))

    return {
        "residual_total": residual_total,
        "residual_p": residual_p,
        "residual_u": residual_u,
        "residual_v": residual_v
    }


# =========================================================
# Run one solver
# =========================================================

def run_solver(method, grid, config):

    state = initial_condition(grid)

    print(f"\nRunning {method} solver...")
    print("----------------------------------------")

    state, iterations, converged, history, cpu_time = solve_flow(
        grid,
        state,
        config,
        method=method,
        max_iterations=MAX_ITERATIONS,
        report_interval=REPORT_INTERVAL
    )

    # Evaluate all solvers using the same residual calculation
    residuals = calculate_final_residuals(
        grid,
        state,
        config
    )

    print(f"Iterations: {iterations}")
    print(f"CPU time: {cpu_time:.4f} s")
    print(f"Final RMS residual: {residuals['residual_total']:.6e}")

    return {
        "method": method,
        "iterations": iterations,
        "cpu_time": cpu_time,
        "converged": converged,
        **residuals
    }


# =========================================================
# Print comparison table
# =========================================================

def print_comparison_table(results, config):

    print("\n" + "=" * 100)
    print("                 SOLVER COMPARISON: LID-DRIVEN CAVITY")
    print("=" * 100)

    # Parameters displayed as table caption
    print(
        f"Parameters: Grid = {config.nx}x{config.ny} | "
        f"Domain = {config.width}x{config.height} | "
        f"Re = {config.Re} | "
        f"beta = {config.beta} | "
        f"A = {config.A} | "
        f"dt = {config.dt} | "
        f"w = {config.w} | "
        f"Tolerance = {config.tolerance} | "
        f"uwall = {config.uwall}"
    )

    print("-" * 100)

    headers = [
        "Method",
        "Iterations",
        "CPU time (s)",
        "Total residual",
        "Pressure residual",
        "u residual",
        "v residual",
        "Converged"
    ]

    print(
        f"{headers[0]:<10}"
        f"{headers[1]:>12}"
        f"{headers[2]:>14}"
        f"{headers[3]:>19}"
        f"{headers[4]:>19}"
        f"{headers[5]:>13}"
        f"{headers[6]:>13}"
        f"{headers[7]:>10}"
    )

    print("-" * 100)

    for result in results:

        print(
            f"{result['method']:<10}"
            f"{result['iterations']:>12}"
            f"{result['cpu_time']:>14.4f}"
            f"{result['residual_total']:>19.3e}"
            f"{result['residual_p']:>19.3e}"
            f"{result['residual_u']:>13.3e}"
            f"{result['residual_v']:>13.3e}"
            f"{str(result['converged']):>10}"
        )

    print("=" * 100)


# =========================================================
# Save comparison table
# =========================================================

def save_comparison(results, config):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = RESULTS_DIR / "solver_comparison.csv"

    # Include simulation parameters in the CSV
    # so the results remain identifiable independently.

    fieldnames = [
        "method",
        "nx",
        "ny",
        "width",
        "height",
        "Re",
        "beta",
        "A",
        "dt",
        "w",
        "tolerance",
        "uwall",
        "iterations",
        "cpu_time",
        "residual_total",
        "residual_p",
        "residual_u",
        "residual_v",
        "converged"
    ]

    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for result in results:

            row = {
                "nx": config.nx,
                "ny": config.ny,
                "width": config.width,
                "height": config.height,
                "Re": config.Re,
                "beta": config.beta,
                "A": config.A,
                "dt": config.dt,
                "w": config.w,
                "tolerance": config.tolerance,
                "uwall": config.uwall,
                **result
            }

            writer.writerow(row)

    print(f"\nResults saved to: {csv_path}")


# =========================================================
# Main execution
# =========================================================

def run_solver_comparison():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    config = create_config()

    grid = Grid(
        config.nx,
        config.ny,
        config.width,
        config.height
    )

    results = []

    print("\nStarting solver comparison")
    print("===========================")

    # Run all methods with identical parameters
    # and identical initial conditions.

    for method in METHODS:

        result = run_solver(
            method,
            grid,
            config
        )

        results.append(result)

    # Print final comparison table
    print_comparison_table(results, config)

    # Save results
    save_comparison(results, config)


if __name__ == "__main__":
    run_solver_comparison()

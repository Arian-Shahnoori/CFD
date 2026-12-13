import numpy as np

from src.grid import Grid
from src.simulation import solve_flow
from src.postprocessing import (
    plot_flow_fields,
    plot_convergence_history
)


def run_study(
    study_name,
    config,
    initial_condition,
    method="APF",
    report_interval=100
):
    # --------------------------------------------------
    # Grid and initial condition
    # --------------------------------------------------

    grid = Grid(
        nx=config.nx,
        ny=config.ny,
        width=config.width,
        height=config.height
    )

    state = initial_condition(grid)

    # --------------------------------------------------
    # Solve
    # --------------------------------------------------

    state, iterations, converged, history, cpu_time = solve_flow(
        grid=grid,
        state=state,
        config=config,
        method=method,
        max_iterations=100000,
        report_interval=report_interval
    )

    steady_state = state

    # --------------------------------------------------
    # Postprocessing
    # --------------------------------------------------

    title = (
        f"{study_name} | "
        f"{method} method | "
        f"Re = {config.Re} | "
        f"dt = {config.dt} | "
        f"A = {config.A} | "
        f"w = {config.w} | "
        f"Grid = {grid.nx} x {grid.ny}"
    )

    plot_flow_fields(
        grid,
        steady_state,
        title=title
    )

    history = history

    iterations = np.asarray(history["iteration"])
    rhs_norms = np.asarray(history["rhs"]).T

    plot_convergence_history(
        iterations,
        rhs_norms[:, 0],
        rhs_norms[:, 1],
        rhs_norms[:, 2],
        title=title,
        quantity="Residual norms"
    )

    # --------------------------------------------------
    # Print results
    # --------------------------------------------------

    print(f"\n{study_name}")
    print("-" * 40)
    print(f"Problem:       {config.problem}")
    print(f"Method:        {method}")
    print(f"Reynolds:      {config.Re}")
    print(f"Grid:          {grid.nx} x {grid.ny}")
    print(f"Time step:     {config.dt}")
    print(f"Top wall:      {config.uwall}")
    print(f"Iterations:    {iterations[-1]}")
    print(f"Converged:     {converged}")
    print(f"CPU time:      {cpu_time:.3f} s")

    return state, iterations, converged, history, cpu_time
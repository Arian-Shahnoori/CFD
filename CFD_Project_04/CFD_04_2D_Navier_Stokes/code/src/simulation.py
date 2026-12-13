import time
import numpy as np

from src.boundary_conditions import apply_boundary_conditions
from src.solvers.apf_solver import apf_step
from src.solvers.rk4_solver import rk4_step
from src.solvers.direct_solver import direct_step
from src.diagnostics import update_norm, rhs_norm


def solve_flow(
    grid,
    state,
    config,
    method="RK4",
    max_iterations=10000,
    report_interval=50
):
    """
    Run the selected numerical solver until convergence.
    Print configuration parameters once and convergence metrics
    at regular intervals.
    """

    state = state.copy()

    # ---------------------------------------------
    # Print simulation configuration
    # ---------------------------------------------

    print(f"\nStarting {method.upper()} simulation")
    print("-" * 75)

    print("Simulation configuration:")

    for name, value in vars(config).items():
        print(f"{name:20s}: {value}")

    print(f"{'method':20s}: {method.upper()}")
    print(f"{'max_iterations':20s}: {max_iterations}")
    print(f"{'report_interval':20s}: {report_interval}")

    print("-" * 75)

    # ---------------------------------------------
    # Apply initial boundary conditions
    # ---------------------------------------------

    state = apply_boundary_conditions(
        state, grid, config.problem, config.uwall
    )

    # ---------------------------------------------
    # Initialize convergence history
    # ---------------------------------------------

    history = {
        "iteration": [],
        "update": [[], [], []],
        "rhs": [[], [], []]
    }

    start_time = time.perf_counter()
    converged = False
    iteration = 0

    # ---------------------------------------------
    # Main solution loop
    # ---------------------------------------------

    for iteration in range(1, max_iterations + 1):

        old_state = state.copy()

        # Numerical solution update
        if method.upper() == "APF":

            state = apf_step(
                grid, state, config,
                config.dt, config.w, config.problem
            )

        elif method.upper() == "RK4":

            state = rk4_step(
                grid, state, config,
                config.dt, config.problem, config.uwall
            )

        elif method.upper() == "DIRECT":

            state = direct_step(
                grid, state, config,
                config.dt, config.w, config.problem
            )

        else:
            raise ValueError("Method must be 'APF' or 'RK4'.")

        # Apply boundary conditions
        state = apply_boundary_conditions(
            state, grid, config.problem, config.uwall
        )

        # Calculate convergence measures
        delta_norm = np.asarray(
            update_norm(grid, old_state, state)
        ).reshape(-1)

        residual_norm = np.asarray(
            rhs_norm(grid, state, config)
        ).reshape(-1)

        # Store history
        history["iteration"].append(iteration)

        for k in range(3):
            history["update"][k].append(delta_norm[k])
            history["rhs"][k].append(residual_norm[k])

        # Check convergence
        if np.max(delta_norm) < config.tolerance:
            converged = True

        # Print progress
        show_progress = (
            report_interval is not None
            and report_interval > 0
            and iteration % report_interval == 0
        )

        if show_progress or converged or iteration == max_iterations:

            elapsed_time = time.perf_counter() - start_time

            print(
                f"Iteration {iteration:6d} | "
                f"dP = {delta_norm[0]:.3e} | "
                f"du = {delta_norm[1]:.3e} | "
                f"dv = {delta_norm[2]:.3e}"
            )

            print(
                f"                 "
                f"RP = {residual_norm[0]:.3e} | "
                f"Ru = {residual_norm[1]:.3e} | "
                f"Rv = {residual_norm[2]:.3e} | "
                f"Time = {elapsed_time:.2f} s"
            )

        if converged:
            break

    # ---------------------------------------------
    # Final results
    # ---------------------------------------------

    cpu_time = time.perf_counter() - start_time

    print("-" * 75)

    if converged:
        print(f"Converged after {iteration} iterations.")
    else:
        print(f"Maximum iterations reached ({max_iterations}).")

    print(f"CPU time: {cpu_time:.3f} s")
    print("-" * 75)

    return state, iteration, converged, history, cpu_time

from src.rhs import calculate_rhs
from src.boundary_conditions import apply_boundary_conditions


def rk4_step(grid, state, config, dt, problem, uwall=0.0):
    """
    Perform one classical fourth-order Runge-Kutta step.
    """

    # Apply boundary conditions to initial state
    state = state.copy()
    state = apply_boundary_conditions(state, grid, problem, uwall)

    # Stage 1
    k1 = calculate_rhs(grid, state, config)

    # Stage 2
    state2 = state + (dt / 2) * k1
    state2 = apply_boundary_conditions(state2, grid, problem, uwall)
    k2 = calculate_rhs(grid, state2, config)

    # Stage 3
    state3 = state + (dt / 2) * k2
    state3 = apply_boundary_conditions(state3, grid, problem, uwall)
    k3 = calculate_rhs(grid, state3, config)

    # Stage 4
    state4 = state + dt * k3
    state4 = apply_boundary_conditions(state4, grid, problem, uwall)
    k4 = calculate_rhs(grid, state4, config)

    # Final RK4 update
    updated_state = state + (dt / 6) * (
        k1 + 2*k2 + 2*k3 + k4
    )

    # Apply boundary conditions to final state
    updated_state = apply_boundary_conditions(
        updated_state, grid, problem, uwall
    )

    return updated_state

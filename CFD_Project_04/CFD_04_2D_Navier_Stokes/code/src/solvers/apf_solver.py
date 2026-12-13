
import numpy as np

from src.fluxes import (
    FJAx, FJBx, FJCx,
    FJAy, FJBy, FJCy
)

from src.rhs import calculate_rhs


# =========================================================
# Block tridiagonal linear solver
# =========================================================

def solve_block_system(matrix, rhs):

    n = matrix.shape[0]

    if matrix.shape != (n, n, 3, 3):
        raise ValueError(
            "Matrix must have shape (n, n, 3, 3)."
        )

    rhs = np.asarray(rhs, dtype=float)

    if rhs.size != 3 * n:
        raise ValueError(
            f"RHS must contain {3*n} elements, "
            f"but received {rhs.size}."
        )

    rhs = rhs.reshape(n, 3)

    # -----------------------------------------------------
    # Forward elimination
    # -----------------------------------------------------

    C_star = np.zeros((n, 3, 3))
    d_star = np.zeros((n, 3))

    for i in range(n):

        B = matrix[i, i]

        if i == 0:

            modified_B = B
            modified_rhs = rhs[i]

        else:

            A = matrix[i, i - 1]

            modified_B = B - A @ C_star[i - 1]

            modified_rhs = (
                rhs[i] - A @ d_star[i - 1]
            )

        # Modified upper diagonal
        if i < n - 1:

            C = matrix[i, i + 1]

            C_star[i] = np.linalg.solve(
                modified_B,
                C
            )

        # Modified RHS
        d_star[i] = np.linalg.solve(
            modified_B,
            modified_rhs
        )

    # -----------------------------------------------------
    # Back substitution
    # -----------------------------------------------------

    solution = np.zeros((n, 3))

    solution[-1] = d_star[-1]

    for i in range(n - 2, -1, -1):

        solution[i] = (
            d_star[i]
            - C_star[i] @ solution[i + 1]
        )

    return solution


# =========================================================
# First directional sweep: X direction
# =========================================================

def build_x_sweep_matrix(grid, j, state, config, dt, problem):

    nx = grid.nx

    matrix = np.zeros((nx + 2, nx + 2, 3, 3))

    GC = np.eye(3)

    # Pressure: zero normal gradient
    # Velocity: prescribed boundary values
    BC_left = np.diag([-1.0, 1.0, 1.0])

    # Left boundary
    matrix[0, 0] = GC
    matrix[0, 1] = BC_left

    # Right boundary
    if problem.lower() == "duct":

        # Pressure: prescribed value
        # Velocity: zero normal gradient
        BC_right = np.diag([1.0, -1.0, -1.0])

    elif problem.lower() == "cavity":

        # Pressure: zero normal gradient
        # Velocity: no-slip
        BC_right = np.diag([-1.0, 1.0, 1.0])

    else:
        raise ValueError(
            f"Unsupported problem: {problem}"
        )

    matrix[nx + 1, nx + 1] = GC
    matrix[nx + 1, nx] = BC_right

    # Interior coefficients
    for i in range(1, nx + 1):

        matrix[i, i] = (
            np.eye(3) / dt
            + FJBx(grid, i, j, state, config)
        )

        matrix[i, i - 1] = FJAx(grid, i, j, state, config)
        matrix[i, i + 1] = FJCx(grid, i, j, state, config)

    return matrix


# =========================================================
# Second directional sweep: Y direction
# =========================================================

def build_y_sweep_matrix(grid, i, state, config, dt):

    ny = grid.ny

    matrix = np.zeros((ny + 2, ny + 2, 3, 3))

    GC = np.eye(3)

    # Pressure: zero normal gradient
    # Velocity: prescribed wall velocity
    BC = np.diag([-1.0, 1.0, 1.0])

    # Bottom boundary
    matrix[0, 0] = GC
    matrix[0, 1] = BC

    # Top boundary
    matrix[ny + 1, ny + 1] = GC
    matrix[ny + 1, ny] = BC

    # Interior coefficients
    for j in range(1, ny + 1):

        matrix[j, j] = (
            np.eye(3)
            + dt * FJBy(grid, i, j, state, config)
        )

        matrix[j, j - 1] = dt * FJAy(grid, i, j, state, config)
        matrix[j, j + 1] = dt * FJCy(grid, i, j, state, config)

    return matrix


# =========================================================
# APF correction calculation
# =========================================================

def calculate_apf_correction(grid, state, config, dt, problem):

    nx = grid.nx
    ny = grid.ny

    # Calculate RHS
    rhs = calculate_rhs(grid, state, config)

    # -----------------------------------------------------
    # First sweep: X direction
    # -----------------------------------------------------

    delta_u_tilde = np.zeros_like(state)

    for j in range(1, ny + 1):

        matrix_x = build_x_sweep_matrix(
            grid, j, state, config, dt, problem
        )

        rhs_line = rhs[:, j, :].reshape(-1)

        solution = solve_block_system(
            matrix_x,
            rhs_line
        )

        delta_u_tilde[1:nx + 1, j, :] = solution[1:nx + 1, :]

    # -----------------------------------------------------
    # Second sweep: Y direction
    # -----------------------------------------------------

    delta_u = np.zeros_like(state)

    for i in range(1, nx + 1):

        matrix_y = build_y_sweep_matrix(
            grid, i, state, config, dt
        )

        rhs_line = delta_u_tilde[i, :, :].reshape(-1)

        solution = solve_block_system(
            matrix_y,
            rhs_line
        )

        delta_u[i, 1:ny + 1, :] = solution[1:ny + 1, :]

    return delta_u


# =========================================================
# APF solution update
# =========================================================

def apf_step(grid, state, config, dt, w, problem):

    delta_u = calculate_apf_correction(
        grid, state, config, dt, problem
    )

    updated_state = state + w * delta_u

    return updated_state


import numpy as np

from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from src.fluxes import (
    FJAx, FJBx, FJCx,
    FJAy, FJBy, FJCy
)

from src.rhs import calculate_rhs


# =========================================================
# Sparse block matrix assembly
# =========================================================

def add_block(rows, cols, values, block_row, block_col, block):

    block = np.asarray(block, dtype=float)

    if block.shape != (3, 3):
        raise ValueError(
            f"Expected a 3x3 block, received {block.shape}"
        )

    # Find nonzero elements of the block
    r, c = np.nonzero(block)

    # Convert block indices to scalar matrix indices
    rows.extend((3 * block_row + r).tolist())
    cols.extend((3 * block_col + c).tolist())
    values.extend(block[r, c].tolist())


# =========================================================
# Construct the complete 2D direct matrix
# =========================================================

def build_direct_matrix(grid, state, config, dt, problem):

    nx = grid.nx
    ny = grid.ny

    if dt <= 0:
        raise ValueError("dt must be positive.")

    problem = problem.lower()

    if problem not in ("duct", "cavity"):
        raise ValueError(f"Unsupported problem: {problem}")

    # Include ghost cells in the system
    nx_total = nx + 2
    ny_total = ny + 2

    n_blocks = nx_total * ny_total
    n_unknowns = 3 * n_blocks

    I = np.eye(3)

    # -----------------------------------------------------
    # Boundary-condition blocks
    # -----------------------------------------------------

    # Left boundary:
    # Pressure: zero normal gradient
    # Velocity: prescribed boundary values

    BC_left = np.diag([-1.0, 1.0, 1.0])

    # Right boundary
    if problem == "duct":

        # Pressure: prescribed value
        # Velocity: zero normal gradient

        BC_right = np.diag([1.0, -1.0, -1.0])

    else:

        # Pressure: zero normal gradient
        # Velocity: no-slip

        BC_right = np.diag([-1.0, 1.0, 1.0])

    # Bottom and top boundaries
    # Pressure: zero normal gradient
    # Velocity: prescribed wall values

    BC_bottom = np.diag([-1.0, 1.0, 1.0])
    BC_top = np.diag([-1.0, 1.0, 1.0])

    # -----------------------------------------------------
    # Sparse matrix storage
    # -----------------------------------------------------

    rows = []
    cols = []
    values = []

    # Block index for state[i, j, :]
    # Uses the same C-order as NumPy's ravel()
    def block_index(i, j):
        return i * ny_total + j

    # -----------------------------------------------------
    # Interior equations: five-point block stencil
    # -----------------------------------------------------

    for i in range(1, nx + 1):

        for j in range(1, ny + 1):

            k = block_index(i, j)

            # Diagonal block
            # I/dt + FJBx + FJBy

            A_center = (
                I / dt
                + FJBx(grid, i, j, state, config)
                + FJBy(grid, i, j, state, config)
            )

            # West neighbor
            A_west = FJAx(
                grid, i, j, state, config
            )

            # East neighbor
            A_east = FJCx(
                grid, i, j, state, config
            )

            # South neighbor
            A_south = FJAy(
                grid, i, j, state, config
            )

            # North neighbor
            A_north = FJCy(
                grid, i, j, state, config
            )

            # Add the five blocks to the global matrix

            add_block(
                rows, cols, values,
                k, k, A_center
            )

            add_block(
                rows, cols, values,
                k, block_index(i - 1, j), A_west
            )

            add_block(
                rows, cols, values,
                k, block_index(i + 1, j), A_east
            )

            add_block(
                rows, cols, values,
                k, block_index(i, j - 1), A_south
            )

            add_block(
                rows, cols, values,
                k, block_index(i, j + 1), A_north
            )

    # -----------------------------------------------------
    # Left boundary equations
    # -----------------------------------------------------

    for j in range(1, ny + 1):

        k_boundary = block_index(0, j)
        k_interior = block_index(1, j)

        add_block(
            rows, cols, values,
            k_boundary, k_boundary, I
        )

        add_block(
            rows, cols, values,
            k_boundary, k_interior, BC_left
        )

    # -----------------------------------------------------
    # Right boundary equations
    # -----------------------------------------------------

    for j in range(1, ny + 1):

        k_boundary = block_index(nx + 1, j)
        k_interior = block_index(nx, j)

        add_block(
            rows, cols, values,
            k_boundary, k_boundary, I
        )

        add_block(
            rows, cols, values,
            k_boundary, k_interior, BC_right
        )

    # -----------------------------------------------------
    # Bottom boundary equations
    # -----------------------------------------------------

    for i in range(1, nx + 1):

        k_boundary = block_index(i, 0)
        k_interior = block_index(i, 1)

        add_block(
            rows, cols, values,
            k_boundary, k_boundary, I
        )

        add_block(
            rows, cols, values,
            k_boundary, k_interior, BC_bottom
        )

    # -----------------------------------------------------
    # Top boundary equations
    # -----------------------------------------------------

    for i in range(1, nx + 1):

        k_boundary = block_index(i, ny + 1)
        k_interior = block_index(i, ny)

        add_block(
            rows, cols, values,
            k_boundary, k_boundary, I
        )

        add_block(
            rows, cols, values,
            k_boundary, k_interior, BC_top
        )

    # -----------------------------------------------------
    # Corner ghost cells
    # -----------------------------------------------------

    corners = [
        (0, 0),
        (0, ny + 1),
        (nx + 1, 0),
        (nx + 1, ny + 1)
    ]

    for i, j in corners:

        k = block_index(i, j)

        add_block(
            rows, cols, values,
            k, k, I
        )

    # -----------------------------------------------------
    # Assemble sparse matrix
    # -----------------------------------------------------

    matrix = coo_matrix(
        (values, (rows, cols)),
        shape=(n_unknowns, n_unknowns)
    ).tocsr()

    return matrix


# =========================================================
# Calculate direct correction
# =========================================================

def calculate_direct_correction(grid, state, config, dt, problem):

    # Calculate RHS
    rhs = calculate_rhs(grid, state, config)

    # Build complete 2D matrix
    matrix = build_direct_matrix(
        grid,
        state,
        config,
        dt,
        problem
    )

    # Flatten RHS in the same ordering as matrix unknowns
    rhs_vector = rhs.reshape(-1)

    # Solve the entire system simultaneously
    solution = spsolve(matrix, rhs_vector)

    if not np.all(np.isfinite(solution)):
        raise RuntimeError(
            "Direct solver returned non-finite values. "
            "Check matrix singularity and pressure reference."
        )

    # Restore original state-array dimensions
    delta_u = solution.reshape(
        grid.nx + 2,
        grid.ny + 2,
        3
    )

    return delta_u


# =========================================================
# Direct solution update
# =========================================================

def direct_step(grid, state, config, dt, w, problem):

    delta_u = calculate_direct_correction(
        grid,
        state,
        config,
        dt,
        problem
    )

    updated_state = state + w * delta_u

    return updated_state

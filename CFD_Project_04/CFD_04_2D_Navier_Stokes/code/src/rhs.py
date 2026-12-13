import numpy as np

from src.fluxes import calculate_face_fluxes


# Variable indices
P = 0
U = 1
V = 2


def calculate_rhs(grid, state, config):
    """
    Assemble the right-hand side of the discretized
    continuity and momentum equations.
    """

    dx = grid.dx
    dy = grid.dy

    # Calculate face fluxes
    F_e, F_w, F_n, F_s = calculate_face_fluxes(
        grid, state, config
    )

    # -----------------------------------------------------
    # Flux divergence
    # -----------------------------------------------------

    rhs_interior = (
        -(F_e - F_w) / dx
        -(F_n - F_s) / dy
    )

    # -----------------------------------------------------
    # Pressure smoothing term
    # -----------------------------------------------------

    p = state[:, :, P]
    p_c = p[1:-1, 1:-1]

    lap_p = (
        (p[2:, 1:-1] - 2 * p_c + p[:-2, 1:-1]) / dx**2
        +
        (p[1:-1, 2:] - 2 * p_c + p[1:-1, :-2]) / dy**2
    )

    rhs_interior[:, :, P] += config.A * dx**2 * lap_p

    # -----------------------------------------------------
    # Assemble full RHS array
    # -----------------------------------------------------

    rhs = np.zeros((grid.nx + 2, grid.ny + 2, 3))

    rhs[1:-1, 1:-1, :] = rhs_interior

    return rhs
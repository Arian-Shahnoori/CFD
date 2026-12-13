import numpy as np

from src.rhs import calculate_rhs


# Variable indices
P = 0
U = 1
V = 2


# =========================================================
# Convergence norms
# =========================================================

def correction_norm(grid, correction):
    """
    Calculate the L2 norm of the APF solution correction
    for pressure, u-velocity and v-velocity.
    """

    correction = correction[1:-1, 1:-1, :]

    return np.sqrt(
        np.mean(correction**2, axis=(0, 1))
    )


def update_norm(grid, old_state, new_state):
    """
    Calculate the L2 norm of the solution change
    between two consecutive iterations.
    """

    delta = (
        new_state[1:-1, 1:-1, :]
        - old_state[1:-1, 1:-1, :]
    )

    return np.sqrt(
        np.mean(delta**2, axis=(0, 1))
    )


def rhs_norm(grid, state, config):
    """
    Calculate the L2 norm of the RHS residual
    for all three governing equations.
    """

    rhs = calculate_rhs(grid, state, config)

    rhs = rhs[1:-1, 1:-1, :]

    return np.sqrt(
        np.mean(rhs**2, axis=(0, 1))
    )


# =========================================================
# Duct flow accuracy
# =========================================================

def duct_velocity_profile(grid, state, x=7.0):
    """
    Extract the u-velocity profile at a specified
    streamwise location.

    If the location lies midway between two cell centres,
    average the two corresponding velocity profiles.
    """

    x_centers = (
        np.arange(grid.nx) + 0.5
    ) * grid.dx

    # Find the nearest cell centre(s)
    distance = np.abs(x_centers - x)

    columns = np.where(
        np.isclose(distance, np.min(distance))
    )[0] + 1

    # Extract and average velocity profiles
    u_profile = np.mean(
        state[columns, 1:grid.ny+1, U],
        axis=0
    )

    # Y coordinates at cell centres
    y = (
        np.arange(grid.ny) + 0.5
    ) * grid.dy

    return y, u_profile


def duct_l2_error(grid, state, x=7.0):
    """
    Calculate the RMS error of the duct velocity profile
    against the fully developed analytical Poiseuille profile.
    """

    y, u_numerical = duct_velocity_profile(
        grid, state, x
    )

    u_exact = 6 * y * (1 - y)

    error = u_numerical - u_exact

    return np.sqrt(np.mean(error**2))
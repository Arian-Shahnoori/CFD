import numpy as np


# Variable indices
P = 0
U = 1
V = 2


# =========================================================
# Face fluxes
# =========================================================

def calculate_face_fluxes(grid, state, config):
    """
    Calculate fluxes at the east, west, north and south
    faces of all interior cells.
    """

    dx = grid.dx
    dy = grid.dy
    Re = config.Re
    beta = config.beta

    # Extract pressure and velocity fields
    p = state[:, :, P]
    u = state[:, :, U]
    v = state[:, :, V]

    # Interior cell values
    p_c = p[1:-1, 1:-1]
    u_c = u[1:-1, 1:-1]
    v_c = v[1:-1, 1:-1]

    # -----------------------------------------------------
    # Face averages
    # -----------------------------------------------------

    # East face
    u_e = 0.5 * (u_c + u[2:, 1:-1])
    v_e = 0.5 * (v_c + v[2:, 1:-1])
    p_e = 0.5 * (p_c + p[2:, 1:-1])

    # West face
    u_w = 0.5 * (u_c + u[:-2, 1:-1])
    v_w = 0.5 * (v_c + v[:-2, 1:-1])
    p_w = 0.5 * (p_c + p[:-2, 1:-1])

    # North face
    u_n = 0.5 * (u_c + u[1:-1, 2:])
    v_n = 0.5 * (v_c + v[1:-1, 2:])
    p_n = 0.5 * (p_c + p[1:-1, 2:])

    # South face
    u_s = 0.5 * (u_c + u[1:-1, :-2])
    v_s = 0.5 * (v_c + v[1:-1, :-2])
    p_s = 0.5 * (p_c + p[1:-1, :-2])

    # -----------------------------------------------------
    # X-direction fluxes
    # -----------------------------------------------------

    F_e = np.empty((grid.nx, grid.ny, 3))
    F_w = np.empty((grid.nx, grid.ny, 3))

    # East face flux
    F_e[:, :, P] = u_e / beta

    F_e[:, :, U] = (
        u_e**2 + p_e
        - (u[2:, 1:-1] - u_c) / (Re * dx)
    )

    F_e[:, :, V] = (
        u_e * v_e
        - (v[2:, 1:-1] - v_c) / (Re * dx)
    )

    # West face flux
    F_w[:, :, P] = u_w / beta

    F_w[:, :, U] = (
        u_w**2 + p_w
        - (u_c - u[:-2, 1:-1]) / (Re * dx)
    )

    F_w[:, :, V] = (
        u_w * v_w
        - (v_c - v[:-2, 1:-1]) / (Re * dx)
    )

    # -----------------------------------------------------
    # Y-direction fluxes
    # -----------------------------------------------------

    F_n = np.empty((grid.nx, grid.ny, 3))
    F_s = np.empty((grid.nx, grid.ny, 3))

    # North face flux
    F_n[:, :, P] = v_n / beta

    F_n[:, :, U] = (
        u_n * v_n
        - (u[1:-1, 2:] - u_c) / (Re * dy)
    )

    F_n[:, :, V] = (
        v_n**2 + p_n
        - (v[1:-1, 2:] - v_c) / (Re * dy)
    )

    # South face flux
    F_s[:, :, P] = v_s / beta

    F_s[:, :, U] = (
        u_s * v_s
        - (u_c - u[1:-1, :-2]) / (Re * dy)
    )

    F_s[:, :, V] = (
        v_s**2 + p_s
        - (v_c - v[1:-1, :-2]) / (Re * dy)
    )

    return F_e, F_w, F_n, F_s


# =========================================================
# Flux Jacobians: X direction
# =========================================================

def FJAx(grid, i, j, state, config):
    """West-face Jacobian contribution in the x-direction."""

    dx = grid.dx
    Re = config.Re
    beta = config.beta

    u = state[:, :, U]
    v = state[:, :, V]

    mat = np.array([
        [0, 1/(2*beta), 0],
        [0.5, (u[i-1,j] + u[i,j])/2 + 1/(Re*dx), 0],
        [0, (v[i-1,j] + v[i,j])/4,
         (u[i-1,j] + u[i,j])/4 + 1/(Re*dx)]
    ])

    return -mat / dx


def FJBx(grid, i, j, state, config):
    """Central Jacobian contribution in the x-direction."""

    dx = grid.dx
    Re = config.Re
    beta = config.beta

    u = state[:, :, U]
    v = state[:, :, V]

    mat_e = np.array([
        [0, 1/(2*beta), 0],
        [0.5, (u[i+1,j] + u[i,j])/2 + 1/(Re*dx), 0],
        [0, (v[i+1,j] + v[i,j])/4,
         (u[i+1,j] + u[i,j])/4 + 1/(Re*dx)]
    ])

    mat_w = np.array([
        [0, 1/(2*beta), 0],
        [0.5, (u[i-1,j] + u[i,j])/2 - 1/(Re*dx), 0],
        [0, (v[i-1,j] + v[i,j])/4,
         (u[i-1,j] + u[i,j])/4 - 1/(Re*dx)]
    ])

    return (mat_e - mat_w) / dx


def FJCx(grid, i, j, state, config):
    """East-face Jacobian contribution in the x-direction."""

    dx = grid.dx
    Re = config.Re
    beta = config.beta

    u = state[:, :, U]
    v = state[:, :, V]

    mat = np.array([
        [0, 1/(2*beta), 0],
        [0.5, (u[i+1,j] + u[i,j])/2 - 1/(Re*dx), 0],
        [0, (v[i+1,j] + v[i,j])/4,
         (u[i+1,j] + u[i,j])/4 - 1/(Re*dx)]
    ])

    return mat / dx


# =========================================================
# Flux Jacobians: Y direction
# =========================================================

def FJAy(grid, i, j, state, config):
    """South-face Jacobian contribution in the y-direction."""

    dy = grid.dy
    Re = config.Re
    beta = config.beta

    u = state[:, :, U]
    v = state[:, :, V]

    mat = np.array([
        [0, 0, 1/(2*beta)],
        [0, (v[i,j-1] + v[i,j])/4 + 1/(Re*dy),
         (u[i,j-1] + u[i,j])/4],
        [0.5, 0,
         (v[i,j-1] + v[i,j])/2 + 1/(Re*dy)]
    ])

    return -mat / dy


def FJBy(grid, i, j, state, config):
    """Central Jacobian contribution in the y-direction."""

    dy = grid.dy
    Re = config.Re
    beta = config.beta

    u = state[:, :, U]
    v = state[:, :, V]

    mat_n = np.array([
        [0, 0, 1/(2*beta)],
        [0, (v[i,j+1] + v[i,j])/4 + 1/(Re*dy),
         (u[i,j+1] + u[i,j])/4],
        [0.5, 0,
         (v[i,j+1] + v[i,j])/2 + 1/(Re*dy)]
    ])

    mat_s = np.array([
        [0, 0, 1/(2*beta)],
        [0, (v[i,j-1] + v[i,j])/4 - 1/(Re*dy),
         (u[i,j-1] + u[i,j])/4],
        [0.5, 0,
         (v[i,j-1] + v[i,j])/2 - 1/(Re*dy)]
    ])

    return (mat_n - mat_s) / dy


def FJCy(grid, i, j, state, config):
    """North-face Jacobian contribution in the y-direction."""

    dy = grid.dy
    Re = config.Re
    beta = config.beta

    u = state[:, :, U]
    v = state[:, :, V]

    mat = np.array([
        [0, 0, 1/(2*beta)],
        [0, (v[i,j+1] + v[i,j])/4 - 1/(Re*dy),
         (u[i,j+1] + u[i,j])/4],
        [0.5, 0,
         (v[i,j+1] + v[i,j])/2 - 1/(Re*dy)]
    ])

    return mat / dy
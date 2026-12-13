# Variable indices
P = 0
U = 1
V = 2


def apply_duct_bc(state, grid):

    nx = grid.nx
    ny = grid.ny

    # Inlet: u = 1, v = 0
    state[0, 1:ny+1, :] = -state[1, 1:ny+1, :]
    state[0, 1:ny+1, U] = 2 - state[1, 1:ny+1, U]

    # Inlet pressure: zero normal gradient
    state[0, 1:ny+1, P] = state[1, 1:ny+1, P]

    # Outlet: zero normal gradient for velocity
    state[nx+1, 1:ny+1, :] = state[nx, 1:ny+1, :]

    # Outlet pressure: p = 0
    state[nx+1, 1:ny+1, P] = -state[nx, 1:ny+1, P]

    # Bottom wall: u = 0, v = 0
    state[1:nx+2, 0, :] = -state[1:nx+2, 1, :]

    # Top wall: u = 0, v = 0
    state[1:nx+2, ny+1, :] = -state[1:nx+2, ny, :]

    # Zero normal pressure gradient at both walls
    state[1:nx+2, 0, P] = state[1:nx+2, 1, P]
    state[1:nx+2, ny+1, P] = state[1:nx+2, ny, P]

    return state


def apply_cavity_bc(state, grid, uwall):

    nx = grid.nx
    ny = grid.ny

    # Left wall: u = 0, v = 0
    state[0, 1:ny+1, :] = -state[1, 1:ny+1, :]

    # Right wall: u = 0, v = 0
    state[nx+1, 1:ny+1, :] = -state[nx, 1:ny+1, :]

    # Zero normal pressure gradient at side walls
    state[0, 1:ny+1, P] = state[1, 1:ny+1, P]
    state[nx+1, 1:ny+1, P] = state[nx, 1:ny+1, P]

    # Bottom wall: u = 0, v = 0
    state[1:nx+2, 0, :] = -state[1:nx+2, 1, :]

    # Top wall: u = uwall, v = 0
    state[1:nx+2, ny+1, :] = -state[1:nx+2, ny, :]
    state[1:nx+2, ny+1, U] = (
        2 * uwall - state[1:nx+2, ny, U]
    )

    # Zero normal pressure gradient at horizontal walls
    state[1:nx+2, 0, P] = state[1:nx+2, 1, P]
    state[1:nx+2, ny+1, P] = state[1:nx+2, ny, P]

    # Pressure reference
    state[0, 5, P] = 0.0

    return state


def apply_boundary_conditions(state, grid, problem, uwall=0.0):
    """Apply physical boundary conditions."""

    if problem.lower() == "duct":
        return apply_duct_bc(state, grid)

    elif problem.lower() == "cavity":
        return apply_cavity_bc(state, grid, uwall)

    else:
        raise ValueError("Unknown flow problem.")
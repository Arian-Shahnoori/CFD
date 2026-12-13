import numpy as np


# Variable indices
P = 0
U = 1
V = 2


def initialize_state(grid, p=0.0, u=0.0, v=0.0):
    """
    Initialize pressure and velocity fields.

    p, u, v can be constants or functions of X and Y.
    """

    X, Y = grid.cell_center_mesh()

    state = np.zeros((grid.nx + 2, grid.ny + 2, 3, 1))

    state[:, :, P, 0] = p(X, Y) if callable(p) else p
    state[:, :, U, 0] = u(X, Y) if callable(u) else u
    state[:, :, V, 0] = v(X, Y) if callable(v) else v

    return state
import numpy as np

from src.config import SimulationConfig
from studies.s00_run_study import run_study


P, U, V = 0, 1, 2


def initial_condition(grid):
    """Sinusoidal initial pressure and velocity fields."""

    state = np.zeros((grid.nx + 2, grid.ny + 2, 3))

    X, Y = grid.cell_center_mesh()

    state[:, :, P] = np.cos(np.pi * X) * np.cos(np.pi * Y)
    state[:, :, U] = np.sin(np.pi * X) * np.sin(2 * np.pi * Y)
    state[:, :, V] = np.sin(2 * np.pi * X) * np.sin(np.pi * Y)

    return state


def create_config():

    return SimulationConfig(
        problem="cavity",
        nx=20,
        ny=20,
        width=1.0,
        height=1.0,
        Re=100,
        beta=1.0,
        A=0.3,
        dt=0.05,
        w=1.3,
        tolerance=1e-6,
        uwall=0.0
    )


def run_stability():

    config = create_config()

    return run_study(
        study_name="Study 1",
        config=config,
        initial_condition=initial_condition,
        method="APF"
    )


if __name__ == "__main__":
    run_stability()
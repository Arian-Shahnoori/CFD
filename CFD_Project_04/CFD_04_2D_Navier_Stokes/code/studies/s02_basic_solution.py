import numpy as np

from src.config import SimulationConfig
from studies.s00_run_study import run_study


def initial_condition(grid):
    """Initially stationary fluid with zero pressure."""

    state = np.zeros((grid.nx + 2, grid.ny + 2, 3))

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
        uwall=1.0
    )


def run_basic_solution():

    config = create_config()

    return run_study(
        study_name="Study 2",
        config=config,
        initial_condition=initial_condition,
        method="RK4"
    )


if __name__ == "__main__":
    run_basic_solution()
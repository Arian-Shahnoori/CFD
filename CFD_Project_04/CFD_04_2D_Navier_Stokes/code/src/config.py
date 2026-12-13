from dataclasses import dataclass


@dataclass
class SimulationConfig:
    # Problem setup
    problem: str = "duct"
    nx: int = 20
    ny: int = 10
    width: float = 8.0
    height: float = 1.0

    # Flow parameters
    Re: float = 50.0
    beta: float = 1.0
    A: float = 0.3

    # Iteration parameters
    dt: float = 1
    w: float = 1.3
    tolerance: float = 1.0e-6

    # Moving-wall velocity (used for the cavity)
    uwall: float = 0.0

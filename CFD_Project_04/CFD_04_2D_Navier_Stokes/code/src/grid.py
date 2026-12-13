import numpy as np


class Grid:
    def __init__(self, nx, ny, width, height):
        self.nx = nx
        self.ny = ny
        self.width = width
        self.height = height

        self.dx = width / nx
        self.dy = height / ny

        # Cell-centre coordinates, including one ghost-cell layer.
        self.x = (np.arange(nx + 2) - 0.5) * self.dx
        self.y = (np.arange(ny + 2) - 0.5) * self.dy

    def cell_center_mesh(self):
        return np.meshgrid(self.x, self.y, indexing="ij")

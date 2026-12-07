
from dataclasses import dataclass

import numpy as np


@dataclass
class MACGrid:
    """Uniform Cartesian MAC grid."""

    L: float
    H: float
    Nx: int
    Ny: int

    def __post_init__(self):
        if self.L <= 0 or self.H <= 0:
            raise ValueError("Domain dimensions must be positive.")

        if self.Nx <= 0 or self.Ny <= 0:
            raise ValueError("Grid dimensions must be positive.")

        # Grid spacing
        self.dx = self.L / self.Nx
        self.dy = self.H / self.Ny

        # Cell centre coordinates
        self.xc = (np.arange(self.Nx) + 0.5) * self.dx
        self.yc = (np.arange(self.Ny) + 0.5) * self.dy

        # Horizontal velocity coordinates (u)
        self.xu = np.arange(self.Nx + 1) * self.dx
        self.yu = self.yc.copy()

        # Vertical velocity coordinates (v)
        self.xv = self.xc.copy()
        self.yv = np.arange(self.Ny + 1) * self.dy

    def create_fields(self):
        """Create empty pressure and velocity arrays."""

        p = np.zeros((self.Ny, self.Nx))
        u = np.zeros((self.Ny, self.Nx + 1))
        v = np.zeros((self.Ny + 1, self.Nx))

        return u, v, p

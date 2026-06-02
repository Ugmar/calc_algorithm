from __future__ import annotations

import numpy as np


class Grid3D:
    """Трёхмерная сетка для интерполяции u = f(x, y, z)"""
    
    def __init__(self, x, y, z, values):
        self.xs = np.asarray(x, dtype=float)
        self.ys = np.asarray(y, dtype=float)
        self.zs = np.asarray(z, dtype=float)
        self.values = np.asarray(values, dtype=float)

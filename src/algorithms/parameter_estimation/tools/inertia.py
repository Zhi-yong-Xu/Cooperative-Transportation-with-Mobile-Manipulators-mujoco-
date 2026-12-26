"""Standard rigid-body inertia basis and vectorized skew operator."""
import numpy as np


PARAMETER_NAMES = ('m', 'h_x', 'h_y', 'h_z', 'I_xx', 'I_yy', 'I_zz', 'I_xy', 'I_xz', 'I_yz')
INERTIA_BASIS = np.array([[[1,0,0],[0,0,0],[0,0,0]], [[0,0,0],[0,1,0],[0,0,0]],
                          [[0,0,0],[0,0,0],[0,0,1]], [[0,1,0],[1,0,0],[0,0,0]],
                          [[0,0,1],[0,0,0],[1,0,0]], [[0,0,0],[0,0,1],[0,1,0]]], dtype=float)


def _skew(v):
    x, y, z = np.moveaxis(v, -1, 0)
    n = np.zeros_like(x)
    return np.stack((n, -z, y, z, n, -x, -y, x, n), axis=-1).reshape(v.shape[:-1]+(3,3))

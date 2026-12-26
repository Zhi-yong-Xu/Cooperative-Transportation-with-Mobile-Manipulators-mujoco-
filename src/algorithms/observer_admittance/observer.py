"""Distributed desired trajectory observer, Eqs. (20)–(22)."""
import numpy as np

from ...trajectories.shared_transport import PoseReference
from .projection import project_rate


def _delta(local, neighbors, anchor):
    error = sum((local - other for other in neighbors), np.zeros_like(local))
    return error if anchor is None else error + (local - anchor)


class DistributedDesiredObserver:
    def __init__(self, initial, params):
        if isinstance(initial, PoseReference):
            initial = [initial.x_W, initial.dx_W, initial.ddx_W]
        else:
            initial = [initial, np.zeros(6), np.zeros(6)]
        self.xva_hat_i_d_W = np.array(initial, dtype=float)
        self.k_xva_i = np.array(params['gain_initial'], dtype=float)
        self.gain_upper = np.asarray(params['gain_upper'])
        self.Gamma_xva_i = np.asarray(params['gamma'])
        self.exponents = np.asarray(params['exponents'])

    def estimate(self):
        return PoseReference(*self.xva_hat_i_d_W.copy())

    def step(self, neighbor_estimates, x_d_anchor_W, dt):
        def xva(ref):
            return np.stack((ref.x_W, ref.dx_W, ref.ddx_W))
        delta_xva = _delta(self.xva_hat_i_d_W, [xva(n) for n in neighbor_estimates],
                           None if x_d_anchor_W is None else xva(x_d_anchor_W))  # (20)
        terms = np.sign(delta_xva) * np.abs(delta_xva)**self.exponents[:, None]
        terms[2] += np.sign(delta_xva[2])
        d_xva = np.vstack((self.xva_hat_i_d_W[1:], np.zeros(6))) - self.k_xva_i[:, None] * terms  # (21)
        dk_xva = project_rate(self.k_xva_i, np.sum(self.Gamma_xva_i * delta_xva**2, axis=1),
                              self.gain_upper)  # (22)
        self.xva_hat_i_d_W = self.xva_hat_i_d_W + dt * d_xva
        self.k_xva_i += dt * dk_xva
        return self.estimate()

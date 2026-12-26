"""paper adaptive impedance and energy tank, (33)-(43), (49)."""
import numpy as np

from ...trajectories.shared_transport import PoseReference
from .projection import project_rate


class PaperAdmittanceController:
    def __init__(self, x_ic_W, dx_ic_W, params):
        self.x_ic_W = np.array(x_ic_W, dtype=float)
        self.dx_ic_W = np.array(dx_ic_W, dtype=float)
        self.M_3_i = np.asarray(params['mass'])
        self.K_3_i = np.array(params['stiffness_initial'], dtype=float)
        self.K_lower = np.asarray(params['stiffness_lower'])
        self.K_upper = np.asarray(params['stiffness_upper'])
        if (self.K_3_i.shape != (6,) or self.K_lower.shape != (6,) or self.K_upper.shape != (6,)
                or np.any(self.K_lower <= 0.) or np.any(self.K_lower > self.K_3_i)
                or np.any(self.K_3_i > self.K_upper)):
            raise ValueError('stiffness bounds must satisfy 0 < lower <= initial <= upper in all six axes')
        self.Gamma_F_i = np.asarray(params['gamma_force'])
        self.s_i = np.asarray(params['power_threshold'])
        self.mu_i = params['recovery']
        self.h_i = params['energy_initial']
        self.h_min, self.h_max = params['energy_min'], params['energy_max']
        self.dh_i = 0.
        self.storage = self.h_i

    def initialize_reference(self, x_ie_W, dx_ie_W):
        self.x_ic_W = np.array(x_ie_W, dtype=float)
        self.dx_ic_W = np.array(dx_ie_W, dtype=float)

    def step(self, nominal, x_ie_W, dx_ie_W, F_iIe_at_r_W, dt):
        Delta_x_i = nominal.x_W - x_ie_W
        Delta_dx_i = nominal.dx_W - dx_ie_W
        self.storage = float(.5 * (self.M_3_i @ Delta_dx_i**2 + self.K_3_i @ Delta_x_i**2) + self.h_i)  # (44)
        B_3_i = 2. * np.sqrt(self.M_3_i * self.K_3_i)  # (34)
        rate = self.Gamma_F_i * np.abs(F_iIe_at_r_W * Delta_x_i)
        p_i = .5 * Delta_x_i**2 * project_rate(
            self.K_3_i, rate, self.K_upper, self.K_lower) - B_3_i * Delta_dx_i**2
        gamma_s_i = np.ones(6)
        np.divide(self.s_i, p_i, out=gamma_s_i, where=p_i >= self.s_i)  # (40), s_i > 0
        delta2_i = ~((p_i > 0.) & (self.h_i <= self.h_min))  # (41)
        dK_3_i = delta2_i * project_rate(
            self.K_3_i, gamma_s_i * rate, self.K_upper, self.K_lower)  # (39)
        recovery = self.mu_i * (B_3_i @ Delta_dx_i**2)
        dh_ek = recovery - .5 * (dK_3_i @ Delta_x_i**2)
        delta1_i = not (dh_ek > 0. and self.h_i >= self.h_max)  # (43)
        self.dh_i = float(delta1_i * dh_ek)  # (42)

        # Backward Euler on the two states of (49), holding the measured
        # input, nominal reference and gains at this collocation point.
        # v_c = v_prev + dt*a_c, x_c = x_prev + dt*v_c. Eliminating x_c
        # and v_c gives the diagonal solve below; no added damping or clamp.
        K, B, M = self.K_3_i, B_3_i, self.M_3_i
        x, v = self.x_ic_W, self.dx_ic_W
        a = (M * nominal.ddx_W - F_iIe_at_r_W + B * (nominal.dx_W - v)
             + K * (nominal.x_W - x - dt * v)) / (M + dt * (B + dt * K))
        self.dx_ic_W = v + dt * a
        self.x_ic_W = x + dt * self.dx_ic_W
        self.K_3_i += dt * dK_3_i
        self.h_i += dt * self.dh_i
        return PoseReference(self.x_ic_W, self.dx_ic_W, a)

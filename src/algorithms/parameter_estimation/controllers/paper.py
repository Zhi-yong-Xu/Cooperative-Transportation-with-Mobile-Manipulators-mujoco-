"""Ren III-B/III-C on the Mecanum/Panda reduced coordinates."""
from typing import NamedTuple

import numpy as np

from ....kinematics import damped_inverse, ee_reference_frame, rpy_chart, rpy_rotation_terms
from ....task_priority import allocate_pe_motion
from ..tools.geometry import rz, shift, skew
from ..tools.paper_dynamics import rigid_reference_regressor


class Observation(NamedTuple):
    jacobian: np.ndarray
    jacobian_rate: np.ndarray
    nominal_jacobian: np.ndarray
    nominal_jacobian_rate: np.ndarray
    object_rotation: np.ndarray
    base_jacobian_rate: np.ndarray
    kinematic_theta_rate: np.ndarray
    rate: np.ndarray


def gradients(Yd, s, gamma_d, Yk, observer_error, alpha, gamma_k, ko):
    """Continuous right-hand sides of (42) and (43); no force-based override."""
    return -gamma_d * (Yd.T @ s), kinematic_update(Yk, observer_error, alpha, gamma_k, ko)


def kinematic_update(Yk, error, alpha, gain, ko):
    return -alpha * gain * (Yk.T @ (ko * error))


def robust_gain(task_slide, geometric_regressor, krc, mu):
    """p.997: choose the lower bound above mu, with a constant denominator below it."""
    return krc * np.linalg.norm(geometric_regressor, ord='fro') / max(task_slide @ task_slide, mu)


def tool_regressor(J, axes, speed):
    """Full affine geometric Y_k for [fixed unit, wrist-frame tool offset (3)]."""
    column = J @ speed
    shift_columns = np.vstack((skew(column[3:]) @ axes, np.zeros((3, 3))))
    return np.column_stack((column, shift_columns))


def rigid_inertia_wrist_prior(theta, board_to_wrist, R_board_wrist):
    """Change coordinates of a nominal inertial prior from the board origin to e."""
    m, h, (xx, yy, zz, xy, xz, yz) = theta[0], theta[1:4], theta[4:]
    I = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    S, H = skew(board_to_wrist), skew(h)
    h_e = R_board_wrist.T @ (h - m * board_to_wrist)
    I_e = R_board_wrist.T @ (I + S @ H + H @ S - m * (S @ S)) @ R_board_wrist
    return np.r_[m, h_e, I_e[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]]


def internal_wrench_regressor(J_e, R_W_e, F_Id_W):
    """(28), affine in the wrist-to-object lever expressed in wrist axes.

    The first column is known (unit coefficient). The other three map the
    unknown lever through moment translation and the dual wrist Jacobian.
    F_Id is expressed about the common object origin, not about the wrist.
    """
    force = F_Id_W[:3]
    lever_columns = np.vstack((np.zeros((3, 3)), -skew(force) @ R_W_e))
    return J_e.T @ np.column_stack((F_Id_W, lever_columns))


class PaperNode:
    def __init__(self, regressor, offset, grasp_rotation, initial, initial_ref, settings, share, internal_target):
        self.robot_regressor = regressor
        self.grasp_rotation, self.share = grasp_rotation, share
        self.settings = settings
        # With scalar beta and rigid grasp, expressing the same object inertial
        # parameters at the wrist absorbs the unknown lever into h and I.
        # Calibration is used only to express the prior, not in the online Yd.
        object_prior = rigid_inertia_wrist_prior(settings['payload_theta_initial'], offset, grasp_rotation)
        self.theta_d = np.r_[settings['robot_inertia_initial_scale'] * regressor.theta_nominal, object_prior]
        self.gamma_d = np.r_[settings['gamma_chassis'], np.tile(settings['gamma_link'], 7),
                             settings['gamma_payload']]
        if (self.theta_d.shape != (90,) or self.gamma_d.shape != (90,) or
                not np.isfinite(self.theta_d).all() or not np.isfinite(self.gamma_d).all() or np.any(self.gamma_d <= 0.)):
            raise ValueError('Expected finite 90-column inertia priors and positive gains (8 robot blocks + payload)')
        self.theta_k = np.array(settings['theta_k_initial_m'], dtype=float)
        self.gamma_k = np.asarray(settings['gamma_k'])
        self.internal_target = np.asarray(internal_target, dtype=float)
        self.theta_id = np.array(settings['theta_id_initial_m'], dtype=float)
        self.gamma_id = np.asarray(settings['gamma_id'], dtype=float)
        if (self.theta_id.shape != (3,) or self.gamma_id.shape != (3,)
                or not np.isfinite(self.theta_id).all() or not np.isfinite(self.gamma_id).all()
                or np.any(self.gamma_id <= 0.)):
            raise ValueError('Expected three finite internal-wrench lever priors and positive gains')
        self.ko = np.asarray(settings['ko'])
        self.ks = np.asarray(settings['ks'])
        self.kv = np.asarray(settings['kv'])
        self.tracking_gain = np.asarray(settings['tracking_gain'])
        self.integral = np.zeros(6)
        self.eta, *_ = rpy_chart(initial.rotation)
        self.reference_eta = self.eta.copy()
        self.xo = np.r_[initial.position, self.eta]
        self.base_bias = np.r_[initial.base_position[:2], initial.heading] - initial_ref[[0, 1, 5]]

    def observe(self, state):
        R = state.rotation @ self.grasp_rotation.T
        self.eta, chart, _, _ = rpy_chart(state.rotation, self.eta)
        J, dJ, omega, base_jacobian_rate = self.robot_regressor.wrist_kinematics(state.heading)
        axes = state.rotation
        tool_shift = axes @ self.theta_k
        G = shift(tool_shift)
        J_hat = G @ J
        J_hat[3:] = chart @ J_hat[3:]
        error = self.xo - np.r_[state.position, self.eta]
        Yk = tool_regressor(J, axes, state.velocity)[:, 1:]
        theta_dot = kinematic_update(Yk, error, self.settings['alpha'], self.gamma_k, self.ko)
        relative_velocity = np.cross(omega, tool_shift) + axes @ theta_dot
        dJ_hat = G @ dJ
        dJ_hat[:3] -= skew(relative_velocity) @ J[3:]
        _, rate_to_world_dot = rpy_rotation_terms(self.eta, chart @ omega)
        chart_dot = -chart @ rate_to_world_dot @ chart
        dJ_hat[3:] = chart @ dJ[3:] + chart_dot @ J[3:]
        return Observation(J_hat, dJ_hat, J, dJ, R, base_jacobian_rate, theta_dot,
                           J_hat @ state.velocity - self.settings['alpha'] * error)

    def motion(self, state, ref, dref, ddref, obs, coupling, coupling_rate, dt,
               ca_velocity=None, ca_acceleration=None, ca_gradient=None,
               ca_gradient_rate=None, base_ref=None):
        J, dJ = obs.jacobian, obs.jacobian_rate
        error = self.xo - ref + self.integral  # (33)
        error_rate = obs.rate - dref + coupling
        self.primary_error = error.copy()
        self.primary_error_rate = error_rate.copy()
        v = dref - coupling - self.tracking_gain * error
        a = ddref - coupling_rate - self.tracking_gain * error_rate
        p = self.settings
        damping = p['lambda_max'], p['delta']
        Js = np.zeros((3, 10))
        Js[:, :3] = rz(state.heading)
        dJs = obs.base_jacobian_rate
        # Use the existing Panda base-following task as the local subtask of (35).
        i = [0, 1, 5]
        bx, bv, ba = (ref, dref, ddref) if base_ref is None else base_ref
        ebase = np.r_[state.base_position[:2], state.heading] - bx[i] - self.base_bias
        ebase[2] = np.arctan2(np.sin(ebase[2]), np.cos(ebase[2]))
        self.subtask_error = ebase.copy()
        w = bv[i] - p['subtask_gain'] * ebase
        dw = ba[i] - p['subtask_gain'] * (Js @ state.velocity - bv[i])
        qr, qrr, self.subtask_min_singular_value, self.ca_nullspace_projector = allocate_pe_motion(
            J, dJ, v, a, Js, dJs, w, dw, damping, ca_velocity, ca_acceleration,
            ca_gradient, ca_gradient_rate, inverse=damped_inverse)
        self.wrist_velocity_command = v  # read-only diagnostics in scenario.before_step
        self.ca_priority_jacobian = J
        # Eq. (33): e and its derivatives above use the integral at time t.
        # Advance it once per control tick, after forming both references.
        self.integral += dt * coupling
        return qr, qrr

    def torque(self, state, obs, motion, dt):
        qr, qrr = motion
        J_e, dJ_e, J_hat = obs.nominal_jacobian, obs.nominal_jacobian_rate, obs.jacobian
        p = self.settings
        s = state.velocity - qr  # (38)
        Yrobot, known_torque = self.robot_regressor.evaluate(state.heading, qr, qrr)
        Yobj = rigid_reference_regressor(state.rotation, J_e @ state.velocity, J_e @ qrr + dJ_e @ qr,
                                 self.robot_regressor.gravity_W, J_e @ qr)
        Yd = np.column_stack((Yrobot, self.share * J_e.T @ Yobj))
        self.dynamic_regressor, self.sliding = Yd, s
        self.dynamic_model_torque = Yd @ self.theta_d + known_torque
        task_slide = J_hat @ s
        # tool_regressor is already geometric (world twist): T_A @ Y_k,
        # not an analytical RPY-rate regressor requiring another T_A factor.
        Yks = tool_regressor(J_e, state.rotation, s)
        kr = robust_gain(task_slide, Yks, p['krc'], p['mu'])
        self.internal_target_W = (obs.object_rotation @ self.internal_target.reshape(2, 3).T).T.ravel()
        Y_id = internal_wrench_regressor(J_e, state.rotation, self.internal_target_W)
        self.internal_feedforward = Y_id @ np.r_[1., self.theta_id]  # (28)
        self.internal_torque = self.internal_feedforward - kr * J_hat.T @ task_slide  # (29)
        u = self.dynamic_model_torque + self.internal_torque - J_hat.T @ (self.ks * task_slide) - self.kv * s  # (41)
        dd = -self.gamma_d * (Yd.T @ s)  # (42)
        self.theta_id_rate = -self.gamma_id * (Y_id[:, 1:].T @ s)  # (44)
        self.theta_id += dt * self.theta_id_rate
        self.theta_d += dt * dd
        self.theta_k += dt * obs.kinematic_theta_rate
        self.xo += dt * obs.rate
        return u, dd, kr


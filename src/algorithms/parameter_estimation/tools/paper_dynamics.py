"""Chassis and arm inertial regressor in the existing reduced Mecanum coordinates."""
import mujoco as mj
import numpy as np

from .inertia import INERTIA_BASIS, PARAMETER_NAMES, _skew
from .dynamics import RobotRegressor, body_groups, embedding


# Spatial inertia basis with linear-first twists, expressed in body axes.
_SPATIAL_BASIS = np.zeros((10, 6, 6))
_SPATIAL_BASIS[0, :3, :3] = np.eye(3)
_SPATIAL_BASIS[1:4, 3:, :3] = _skew(np.eye(3))
_SPATIAL_BASIS[1:4, :3, 3:] = -_skew(np.eye(3))
_SPATIAL_BASIS[4:, 3:, 3:] = INERTIA_BASIS


def motion_cross(v):
    """Spatial motion cross product in [v, omega] order."""
    S = _skew(v[..., 3:])
    X = np.zeros(v.shape[:-1] + (6, 6))
    X[..., :3, :3] = X[..., 3:, 3:] = S
    X[..., :3, 3:] = _skew(v[..., :3])
    return X


def rigid_reference_regressor(R_W_b, V_W, A_ref_W, g_W, V_ref_W):
    """Return the 6x10 inertial regressor at a moving rigidly attached frame.

    The body-frame Coriolis operator is the skew polarization of
    cross_force(V) @ inertia @ V. Unlike a simple split of angular velocities,
    this polarization transforms consistently when shifting the body origin.
    The reference acceleration is the world derivative of the reference twist.
    """
    Rt = R_W_b.swapaxes(-1, -2)

    def rotate(R, v):
        return (R @ v[..., :3, None])[..., 0], (R @ v[..., 3:, None])[..., 0]

    v = np.concatenate(rotate(Rt, V_W), axis=-1)
    vr_lin, vr_ang = rotate(Rt, V_ref_W)
    vr = np.concatenate((vr_lin, vr_ang), axis=-1)
    ar_lin, ar_ang = rotate(Rt, A_ref_W - np.r_[g_W, np.zeros(3)])
    ar = np.concatenate((ar_lin - np.cross(v[..., 3:], vr_lin), ar_ang - np.cross(v[..., 3:], vr_ang)), axis=-1)
    X, Xr = motion_cross(v), motion_cross(vr)
    # C(v) vr = 1/2 [-X(v)^T I vr + I X(v) vr - X(vr)^T I v].
    # The middle term's positive sign is required for Property 2:
    # vr.T C(v) vr = 1/2 vr.T Mdot(v) vr.
    Iv = np.einsum('kij,...j->...ik', _SPATIAL_BASIS, v)
    Ivr = np.einsum('kij,...j->...ik', _SPATIAL_BASIS, vr)
    effective_a = ar + .5 * (X @ vr[..., None])[..., 0]
    Y_inertial = (np.einsum('kij,...j->...ik', _SPATIAL_BASIS, effective_a)
         - .5 * (X.swapaxes(-1, -2) @ Ivr + Xr.swapaxes(-1, -2) @ Iv))
    return np.concatenate((R_W_b @ Y_inertial[..., :3, :], R_W_b @ Y_inertial[..., 3:, :]), axis=-2)


def body_parameters(model, bodies, *, transforms=None):
    """Compute [m, mc, I_O] from MJCF inertials, optionally in new reference frames.

    transforms = (R, p), where R maps body axes into the target frame and p
    is the position of each body origin in that frame. I_O is about its origin.
    """
    masses = model.body_mass[bodies]
    centers = model.body_ipos[bodies]
    axes = np.empty((len(bodies), 3, 3))
    for body, R in zip(bodies, axes):
        mj.mju_quat2Mat(R.ravel(), model.body_iquat[body])
    if transforms is not None:
        rotations, origins = transforms
        centers = origins + (rotations @ centers[..., None])[..., 0]
        axes = rotations @ axes
    inertia = (axes * model.body_inertia[bodies, None, :]) @ axes.transpose(0, 2, 1)
    inertia += masses[:, None, None] * (np.sum(centers**2, axis=1)[:, None, None]*np.eye(3)
                                         - centers[:, :, None]*centers[:, None, :])
    i, j = [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]
    return np.column_stack((masses, masses[:, None]*centers, inertia[:, i, j])).ravel()


class PaperRobotRegressor:
    """Reference-motion regressor of (40)–(42), in the reduced Mecanum coordinates."""

    def __init__(self, nominal, data, robot):
        self.model, self.data, self.robot = nominal, data, robot
        self.gravity_W = nominal.opt.gravity.copy()
        self.rows = np.r_[robot.base_v, robot.arm_v, robot.wheel_v]
        links = tuple(robot.tag + f'panda_link{i}' for i in range(1, 8))
        arm = np.array([nominal.body(name).id for name in links])
        # Bodies sharing this weld id have no internal motion relative to base_footprint.
        chassis = np.flatnonzero((nominal.body_weldid == robot.body) & (nominal.body_mass > 0.))
        if not chassis.size:
            raise ValueError(f'{robot.tag} has no massive fixed chassis bodies')
        d = mj.MjData(nominal)
        mj.mj_kinematics(nominal, d)
        Rt = d.xmat[robot.body].reshape(3, 3).T
        transforms = (Rt @ d.xmat[chassis].reshape(-1, 3, 3), (d.xpos[chassis] - d.xpos[robot.body]) @ Rt.T)
        self.theta_nominal = np.r_[body_parameters(nominal, chassis, transforms=transforms).reshape(-1, 10).sum(0),
                                   body_parameters(nominal, arm)]
        self.frames = np.r_[robot.body, arm]
        self.unknown_bodies = np.r_[chassis, arm]
        known_bodies = np.setdiff1d(np.concatenate(body_groups(nominal, robot)), self.unknown_bodies)
        self.known_dynamics = RobotRegressor(nominal, data, robot, groups=[known_bodies])
        self.names = tuple(f'{name}/{p}' for name in ('chassis', *(x.removeprefix(robot.tag) for x in links))
                           for p in PARAMETER_NAMES)
        self.jac = np.empty((6, nominal.nv))
        self.djac = np.empty_like(self.jac)
        self.J = np.empty((8, 6, 10))
        self.omega = np.empty((8, 6))
        self.acc = np.empty_like(self.omega)

    def wrist_kinematics(self, heading):
        """Nominal wrist Jacobian and its derivative, from encoders and the Mecanum embedding."""
        m, d = self.model, self.data
        site = self.robot.site
        point, body = d.site_xpos[site], m.site_bodyid[site]
        mj.mj_jac(m, d, self.jac[:3], self.jac[3:], point, body)
        mj.mj_jacDot(m, d, self.djac[:3], self.djac[3:], point, body)
        E, E_dot = embedding(d, self.robot, heading)
        J = self.jac[:, self.rows]
        return (J @ E, self.djac[:, self.rows] @ E + J @ E_dot,
                self.jac[3:] @ d.qvel, E_dot[:3])

    def evaluate(self, heading, reference, reference_acc):
        """Return the 10×80 chassis/arm inertial block and the known wheel/hand/armature effort.

        Use measured q, qdot and reference nu_r, nu_dot_r, never measured forces or qacc.
        """
        m, d = self.model, self.data
        E, E_dot = embedding(d, self.robot, heading)
        qdot_r = E @ reference
        qddot_r = E @ reference_acc + E_dot @ reference
        for i, body in enumerate(self.frames):
            point = d.xpos[body]
            mj.mj_jac(m, d, self.jac[:3], self.jac[3:], point, body)
            mj.mj_jacDot(m, d, self.djac[:3], self.djac[3:], point, body)
            J = self.jac[:, self.rows]
            self.J[i] = J @ E
            self.omega[i] = self.jac @ d.qvel
            self.acc[i] = J @ qddot_r + self.djac[:, self.rows] @ qdot_r
        W = rigid_reference_regressor(d.xmat[self.frames].reshape(-1, 3, 3), self.omega, self.acc,
                              self.gravity_W, self.J @ reference)
        Y = (self.J.transpose(0, 2, 1) @ W).transpose(1, 0, 2).reshape(10, -1)
        known_bodies, armature = self.known_dynamics.evaluate(heading, reference, reference_acc)
        return Y, known_bodies[:, 0] + armature

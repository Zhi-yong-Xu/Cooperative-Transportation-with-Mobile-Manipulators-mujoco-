"""Load original MJCF and derive the reduced Mecanum transmission."""
import numpy as np
import mujoco as mj
from ....actuation import disable_motor_limits
from ..contracts import ActuationReport, PayloadState, RobotFeedback
from ..tools.geometry import rz, yaw

WHEELS = ('front_right', 'front_left', 'back_right', 'back_left')


def load_scene(path):
    model = mj.MjModel.from_xml_path(str(path))
    # Dense constraint Jacobian for weld-reaction diagnostics.
    model.opt.jacobian = mj.mjtJacobian.mjJAC_DENSE
    return model


def reset(m, d):
    mj.mj_resetDataKeyframe(m, d, m.key('grasp_init').id)
    mj.mj_forward(m, d)


def wheels_from_model(m, prefix):
    k, radius, slope = [], [], []
    for label in WHEELS:
        hub = m.body(prefix + label + '_wheel_intermediate_link')
        x, y, _ = hub.pos
        b = m.body(prefix + label + '_roller_0_link')
        radial = b.pos.copy()
        axis = m.jnt_axis[m.body_jntadr[b.id]]
        # Rotate roller zero around the +Y hub axis to its phase at the bottom.
        phase = np.arctan2(radial[0], -radial[2])
        c, s = np.cos(phase), np.sin(phase)
        bottom = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ axis
        lam = bottom[1] / bottom[0]
        r = np.linalg.norm(radial[[0, 2]]) + m.geom_size[m.body_geomadr[b.id], 0]
        k.append(np.array([1, lam, -y + lam*x]) / r)
        radius.append(r)
        slope.append(lam)
    return np.array(k), np.array(radius), np.array(slope)


class Robot:
    """State and actuator boundary for one mobile manipulator."""

    def __init__(self, m, d, i, finger_force):
        self._model, self._data = m, d
        self._finger_force = finger_force
        self._nominal = None
        tag = f'robot{i}/'
        self.tag = tag
        self.body = m.body(tag + 'base_footprint').id
        self.site = m.site(tag + 'end_effector_frame').id
        self.sensor_body = m.site_bodyid[self.site]
        self.ft_addresses = [m.sensor(tag + key).adr[0] for key in ('ee_force', 'ee_torque')]
        self.grasp = m.site(f'grasp_r{i}').id
        site_pair = (((m.eq_obj1id == self.grasp) & (m.eq_obj2id == self.site)) |
                     ((m.eq_obj1id == self.site) & (m.eq_obj2id == self.grasp)))
        welds = np.flatnonzero(site_pair & (m.eq_objtype == mj.mjtObj.mjOBJ_SITE) &
                               (m.eq_type == mj.mjtEq.mjEQ_WELD))
        if len(welds) != 1:
            raise ValueError(f'{tag} requires one site weld between the tool and payload')
        self.weld_id = welds[0]
        self.arm_joints = np.array([m.joint(tag + f'panda_joint{j}').id for j in range(1, 8)])
        self.wheel_joints = np.array([m.joint(tag + x + '_wheel_rolling_joint').id for x in WHEELS])
        self.arm_q = m.jnt_qposadr[self.arm_joints].copy()
        self.arm_v = m.jnt_dofadr[self.arm_joints].copy()
        self.wheel_v = m.jnt_dofadr[self.wheel_joints].copy()
        self.arm_u = np.array([m.actuator(tag + f'panda_joint{j}_motor').id for j in range(1, 8)])
        self.wheel_u = np.array([m.actuator(tag + x + '_wheel_rolling_joint').id for x in WHEELS])
        self.finger_u = np.array([m.actuator(tag + f'panda_finger_joint{j}_motor').id for j in (1, 2)])
        self.base_v = np.array([m.joint(tag + name).dofadr[0] for name in ('base_x', 'base_y', 'base_yaw')])
        self.columns = np.r_[self.base_v, self.arm_v]
        self.payload_body = m.body('grasped_object').id
        self.payload_v = m.jnt_dofadr[m.body_jntadr[self.payload_body]] + np.arange(6)
        self.nominal_q = d.qpos[self.arm_q].copy()
        self.k, self.radius, self.slope = wheels_from_model(m, tag)
        self.force_to_motors = np.linalg.pinv(self.k.T)
        disable_motor_limits(m, np.r_[self.wheel_u, self.arm_u])
        self.jp = np.zeros((3, m.nv))
        self.jr = np.zeros((3, m.nv))

    def bind_nominal(self, nominal):
        self._nominal = nominal

    def read_state(self, *, read_weld=True):
        m, d = self._model, self._data
        if self._nominal is not None:
            self._nominal.refresh(d)
        p, r = d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()
        rb = d.xmat[self.body].reshape(3, 3)
        pb = d.xpos[self.body].copy()
        a = yaw(rb)
        t = rz(a)
        mj.mj_jacSite(m, d, self.jp, self.jr, self.site)
        reduced = np.vstack((self.jp, self.jr))[:, self.columns]
        reduced[:, :3] = reduced[:, :3] @ t
        measured = np.r_[t.T @ d.qvel[self.base_v], d.qvel[self.arm_v]]
        slip = d.qvel[self.wheel_v] - self.k @ measured[:3]
        F_ie_W = self._read_weld_wrench() if read_weld else np.zeros(6)
        return RobotFeedback(p, r, pb, a, reduced, measured, d.qpos[self.arm_q], slip, F_ie_W)

    def _read_weld_wrench(self):
        m, d = self._model, self._data
        rows = np.flatnonzero((d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY) &
                              (d.efc_id == self.weld_id))
        if len(rows) != 6:
            raise RuntimeError(f'Expected six active weld rows for {self.tag}, got {len(rows)}')
        jac = d.efc_J.reshape(d.nefc, m.nv)
        # Use the payload's free-joint columns: the planar base alone no longer
        # carries enough information to reconstruct all six weld components.
        reaction = jac[np.ix_(rows, self.payload_v)].T @ d.efc_force[rows]
        force = reaction[:3]
        moment = d.xmat[self.payload_body].reshape(3, 3) @ reaction[3:]
        return np.r_[force, moment - np.cross(d.site_xpos[self.site] - d.xpos[self.payload_body], force)]

    def apply_command(self, tau_i, state):
        """Map reduced command to this robot's actuators and return the applied wheel torque."""
        tau_i = np.asarray(tau_i, dtype=float)
        if tau_i.shape != (10,) or not np.isfinite(tau_i).all():
            raise ValueError(f'{self.tag} requires a finite 10-component reduced command')
        tau_wheel = self.force_to_motors @ tau_i[:3]
        tau_arm = tau_i[3:]
        self._data.ctrl[self.wheel_u] = tau_wheel
        self._data.ctrl[self.arm_u] = tau_arm
        self._data.ctrl[self.finger_u] = self._finger_force
        return ActuationReport(np.zeros(11, dtype=bool), tau_wheel)


class MujocoPayload:
    """Read-only state and grasp calibration for the passive payload."""

    def __init__(self, model, data):
        self._model, self._data = model, data
        self._body = model.body('grasped_object').id
        self._grasps = [model.site(f'grasp_r{i}').id for i in range(1, 5)]

    def read_state(self, *, with_acceleration=False):
        m, d = self._model, self._data
        a_com_minus_g_W = None
        if with_acceleration:
            mj.mj_rnePostConstraint(m, d)
            spatial = np.empty(6)
            mj.mj_objectAcceleration(m, d, mj.mjtObj.mjOBJ_BODY, self._body, spatial, 0)
            a_com_minus_g_W = spatial[3:]
        return PayloadState(d.xpos[self._body].copy(), d.xmat[self._body].reshape(3, 3).copy(),
                            d.xipos[self._body].copy(), a_com_minus_g_W,
                            d.site_xpos[self._grasps], d.site_xmat[self._grasps].reshape(-1, 3, 3))

    def grasp_geometry(self, state):
        """Fixed CAD poses of the payload grasp sites relative to the body origin."""
        rotation = state.rotation.T
        return (np.array([rotation @ (p - state.position) for p in state.grasp_positions]),
                np.array([rotation @ r for r in state.grasp_rotations]))


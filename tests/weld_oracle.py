"""Raw constraint wrench reconstruction and point shifts in world axes."""
import numpy as np
import mujoco


def cross3(a, b):
    """Three-vector cross product with broadcastable leading dimensions."""
    ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
    bx, by, bz = b[..., 0], b[..., 1], b[..., 2]
    return np.stack((ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx), axis=-1)


def weld_rotation_moment(data, r, lam):
    """Moment on site 1 from the quaternion constraint Jacobian transpose."""
    model = r._model
    eq = r.grasp_weld
    s0, s1 = model.eq_obj1id[eq], model.eq_obj2id[eq]
    q0, q1, tmp = np.empty(4), np.empty(4), np.empty(4)
    mujoco.mju_mulQuat(q0, data.xquat[model.site_bodyid[s0]], model.site_quat[s0])
    mujoco.mju_mulQuat(q1, data.xquat[model.site_bodyid[s1]], model.site_quat[s1])
    # Adjoint of omega -> 0.5 * scale * vec(conj(q1) * [0, omega] * q0).
    q0[1:] *= -1
    mujoco.mju_mulQuat(tmp, q1, np.r_[0., lam])
    mujoco.mju_mulQuat(q1, tmp, q0)
    return 0.5 * model.eq_data[eq, 10] * q1[1:]


def weld_wrenches(data, r, rows):
    """Return tool- and board-side loads at their respective weld sites."""
    if rows.size == 0:
        return np.zeros(6), np.zeros(6)
    if rows.size != 6:
        raise ValueError('A solved site weld must have six constraint rows')
    lam = data.efc_force[rows]
    moment = weld_rotation_moment(data, r, lam[3:])
    sign = 1 if r.ee == r._model.eq_obj1id[r.grasp_weld] else -1
    tool = sign * np.r_[lam[:3], moment]
    return tool, -tool


def shift_wrenches(wrenches, from_points, to_points):
    """Move world-axis [force, moment] wrenches between points, in SI units."""
    shifted = wrenches.copy()
    shifted[..., 3:] += cross3(from_points - to_points, wrenches[..., :3])
    return shifted

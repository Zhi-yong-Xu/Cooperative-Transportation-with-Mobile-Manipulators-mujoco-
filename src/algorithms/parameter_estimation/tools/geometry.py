"""Pose and wrench math. All twists use [linear; angular] in world axes."""
import numpy as np
from scipy.spatial.transform import Rotation


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def yaw(r):
    return np.arctan2(r[1, 0], r[0, 0])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def pose_error(pd, rd, p, r):
    return np.r_[pd - p, Rotation.from_matrix(rd @ r.T).as_rotvec()]


def shift(r):
    h = np.eye(6)
    h[:3, 3:] = -skew(r)
    return h


def dls(j, damping, threshold=.14):
    # Apply damping only as singular values become small.
    u, s, vt = np.linalg.svd(j, full_matrices=True)
    lam = damping * np.exp(-(s / threshold)**2)
    inv = (vt[:len(s)].T * np.divide(s, s*s + lam*lam, out=np.zeros_like(s), where=(s*s + lam*lam)>0)) @ u.T
    null = vt[len(s):].T
    return inv, null, s[-1]


def rpy_rate_matrix(roll, pitch, heading):
    """World omega = E @ [roll_dot, pitch_dot, yaw_dot] for Rz Ry Rx."""
    c, s = np.cos(heading), np.sin(heading)
    cp, sp = np.cos(pitch), np.sin(pitch)
    return np.array([[c*cp, -s, 0.], [s*cp, c, 0.], [-sp, 0., 1.]])


def rpy_rate_matrix_dot(pitch, heading, pitch_dot, yaw_dot):
    c, s = np.cos(heading), np.sin(heading)
    cp, sp = np.cos(pitch), np.sin(pitch)
    return np.array([[-s*cp*yaw_dot-c*sp*pitch_dot, -c*yaw_dot, 0.],
                     [c*cp*yaw_dot-s*sp*pitch_dot, -s*yaw_dot, 0.],
                     [-cp*pitch_dot, 0., 0.]])


def grasp_matrix(rs):
    return np.hstack([shift(r).T for r in rs])


def wrench_to_com(wrench, offset):
    """Translate a wrench in world axes, where offset points from the COM to the grasp."""
    force = wrench[..., :3]
    return np.concatenate((force, wrench[..., 3:] + np.cross(offset, force)), axis=-1)


def split_com_wrenches(contact_com, shares):
    resultant = contact_com.sum(axis=0)
    return resultant, contact_com - shares[:, None] * resultant

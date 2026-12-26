"""两种搬运算法共用的运动学：世界系 ZYX 姿态、角速度映射和常秩伪逆导数。"""
import numpy as np


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def yaw_matrix(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def rpy_matrix(eta):
    """Body orientation in world axes, Rz(yaw) Ry(pitch) Rx(roll)."""
    roll, pitch, yaw = eta
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    return yaw_matrix(yaw) @ np.array([[cp, sp * sr, sp * cr],
                                      [0., cr, -sr], [-sp, cp * sr, cp * cr]])


def rpy_rotation_terms(eta, rate):
    """Return T and dT/dt for the world angular velocity omega = T @ rate."""
    pitch, yaw = eta[1:]
    pitch_rate, yaw_rate = rate[1:]
    cp, sp, cy, sy = np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    rate_map = np.array([[cy * cp, -sy, 0.], [sy * cp, cy, 0.], [-sp, 0., 1.]])
    derivative = np.array([[-sy * cp * yaw_rate - cy * sp * pitch_rate, -cy * yaw_rate, 0.],
                           [cy * cp * yaw_rate - sy * sp * pitch_rate, -sy * yaw_rate, 0.],
                           [-cp * pitch_rate, 0., 0.]])
    return rate_map, derivative


def rpy_chart(axes, previous=None):
    """ZYX attitude and the world-omega to RPY-rate map at that attitude."""
    cp = np.hypot(axes[0, 0], axes[1, 0])
    if cp < 1e-4:
        raise ValueError('The ZYX attitude reached the RPY pitch singularity')
    cy, sy = axes[0, 0] / cp, axes[1, 0] / cp
    sp = -axes[2, 0]
    eta = np.array([np.arctan2(axes[2, 1], axes[2, 2]),
                    np.arctan2(sp, cp), np.arctan2(sy, cy)])
    if previous is not None:
        eta = previous + wrap(eta - previous)
    world_to_rate = np.array([[cy / cp, sy / cp, 0.], [-sy, cy, 0.],
                              [cy * sp / cp, sy * sp / cp, 1.]])
    rate_to_world = np.array([[cy * cp, -sy, 0.], [sy * cp, cy, 0.], [-sp, 0., 1.]])
    condition = (1. + abs(sp)) / cp
    return eta, world_to_rate, rate_to_world, condition


def pseudoinverse_rate(matrix, matrix_rate):
    """Moore–Penrose inverse and derivative while the matrix rank is constant."""
    A = np.asarray(matrix, dtype=float)
    dA = np.asarray(matrix_rate, dtype=float)
    if A.ndim != 2 or dA.shape != A.shape:
        raise ValueError('matrix and matrix_rate must be same-shape matrices')
    U, singular, Vt = np.linalg.svd(A, full_matrices=False)
    cutoff = (max(A.shape) * np.finfo(float).eps * singular[0]
              if singular.size else 0.)
    reciprocal = np.divide(1., singular, out=np.zeros_like(singular), where=singular > cutoff)
    Aplus = (Vt.T * reciprocal) @ U.T
    left_null = np.eye(A.shape[0]) - A @ Aplus
    right_null = np.eye(A.shape[1]) - Aplus @ A
    dAplus = (-Aplus @ dA @ Aplus
              + Aplus @ Aplus.T @ dA.T @ left_null
              + right_null @ dA.T @ Aplus.T @ Aplus)
    return Aplus, dAplus


def damped_inverse(J, Jdot, damping, threshold):
    """The Gaussian-damped pseudoinverse (36) and its time derivative.

    J.T f(J J.T) is differentiable at repeated and zero singular values. The
    derivative uses spectral divided differences, not neighboring samples.
    """
    eig, U = np.linalg.eigh(J @ J.T)
    eig = np.maximum(eig, 0.)
    t2 = threshold**2
    damping2 = damping**2 * np.exp(-2.*eig/t2)
    f = 1. / (eig+damping2)
    H = (U*f) @ U.T
    df = -f*f * (1.-2.*damping2/t2)
    delta = eig[:, None] - eig
    divided = np.divide(f[:, None] - f, delta, out=(df[:, None]+df)*.5, where=np.abs(delta)>1e-10)
    Gdot = Jdot @ J.T + J @ Jdot.T
    Hdot = U @ (divided * (U.T @ Gdot @ U)) @ U.T
    return J.T @ H, Jdot.T @ H + J.T @ Hdot


def ee_reference_frame(x, dx, ddx, fixed_rotation, previous):
    """Eq. (18), including analytic first/second derivatives of the local RPY chart."""
    eta, E, _, _ = rpy_chart(rpy_matrix(x[3:]) @ fixed_rotation, previous)
    T, dT = rpy_rotation_terms(x[3:], dx[3:])
    omega = T @ dx[3:]
    local_rate = E @ omega
    _, dTlocal = rpy_rotation_terms(eta, local_rate)
    local_acc = E @ (T @ ddx[3:] + dT @ dx[3:] - dTlocal @ local_rate)
    return np.r_[x[:3], eta], np.r_[dx[:3], local_rate], np.r_[ddx[:3], local_acc]

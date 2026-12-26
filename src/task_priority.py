"""PE redundant velocity/acceleration allocation shared by both simulation options."""
import numpy as np

from .kinematics import damped_inverse, pseudoinverse_rate


def allocate_pe_motion(J, dJ, v, a, Js, dJs, w, dw, damping, ca_velocity, ca_acceleration,
                       ca_gradient, ca_gradient_rate, *, inverse=damped_inverse):
    """PE (35)-(36) with its clearance extension; Js specifies velocity coordinates."""
    primary, dprimary = inverse(J, dJ, *damping)  # (36)
    N = np.eye(10) - primary @ J
    dN = -dprimary @ J - primary @ dJ
    projected_task = Js @ N
    min_sigma = np.linalg.svd(projected_task, compute_uv=False)[-1]
    projected, dprojected = inverse(projected_task, dJs @ N + Js @ dN, *damping)
    secondary = N @ projected
    dsecondary = dN @ projected + N @ dprojected
    # Decompose the original primary/subtask command first:
    # q_primary + q_base = P v + secondary w.
    q_primary = primary @ v
    dq_primary = primary @ a + dprimary @ v
    base_error = w - Js @ q_primary
    dbase_error = dw - dJs @ q_primary - Js @ dq_primary
    q_base = secondary @ base_error
    dq_base = dsecondary @ base_error + secondary @ dbase_error

    if ca_velocity is None:
        ca_velocity = np.zeros(10)
    if ca_acceleration is None:
        ca_acceleration = np.zeros(10)
    ca_velocity = np.asarray(ca_velocity, dtype=float)
    ca_acceleration = np.asarray(ca_acceleration, dtype=float)
    if ca_velocity.shape != (10,) or ca_acceleration.shape != (10,):
        raise ValueError('Collision-avoidance velocity and acceleration must be 10-vectors')
    if ca_gradient is None:
        ca_gradient = np.zeros(10)
    if ca_gradient_rate is None:
        ca_gradient_rate = np.zeros(10)
    ca_gradient = np.asarray(ca_gradient, dtype=float)
    ca_gradient_rate = np.asarray(ca_gradient_rate, dtype=float)
    if ca_gradient.shape != (10,) or ca_gradient_rate.shape != (10,):
        raise ValueError('Collision-avoidance gradients must be 10-vectors')

    # Priority is primary wrist task > CA > the existing base-following
    # subtask.  The exact Moore--Penrose null-space is used for the
    # composition boundary; the paper's damped inverses above remain
    # unchanged inside the primary and base references.
    Jpinv, dJpinv = pseudoinverse_rate(J, dJ)
    N_exact = np.eye(10) - Jpinv @ J
    dN_exact = -dJpinv @ J - Jpinv @ dJ
    # q_base already contains N from Eq. (35). Its damped N is not
    # idempotent: multiplying it twice changes even an obstacle-free task.
    ca_projector = np.eye(10)
    dca_projector = np.zeros((10, 10))
    ca_priority_active = False
    ca_velocity_projector = N
    dca_velocity_projector = dN
    if np.any(ca_velocity) or np.any(ca_acceleration):
        ca_velocity_projector = N_exact
        dca_velocity_projector = dN_exact
    h = ca_gradient.reshape(1, -1)
    # Differentiate the gated selected-pair gradient on its smooth branch.
    # The CA task module resets this finite-difference derivative to zero
    # when its selected geometry pair switches.
    dh = ca_gradient_rate.reshape(1, -1)
    if np.linalg.norm(ca_velocity) > 1.e-12 and np.linalg.norm(h) > 1.e-12:
        h1 = h @ N_exact
        dh1 = dh @ N_exact + h @ dN_exact
        hh = (h1 @ h1.T).item()
        if hh > 1.e-14:
            ca_priority_active = True
            hpinv = h1.T / hh
            dhh = (dh1 @ h1.T + h1 @ dh1.T).item()
            dhpinv = dh1.T / hh - h1.T * dhh / (hh * hh)
            ca_projector = N_exact - hpinv @ h1
            dca_projector = dN_exact - dhpinv @ h1 - hpinv @ dh1
            ca_velocity_projector = N_exact
            dca_velocity_projector = dN_exact

    q_ca = ca_velocity_projector @ ca_velocity
    dq_ca = dca_velocity_projector @ ca_velocity + ca_velocity_projector @ ca_acceleration
    q_base_safe = ca_projector @ q_base
    dq_base_safe = dca_projector @ q_base + ca_projector @ dq_base
    qr = q_primary + q_ca + q_base_safe
    qrr = dq_primary + dq_ca + dq_base_safe
    return qr, qrr, min_sigma, ca_projector if ca_priority_active else N_exact

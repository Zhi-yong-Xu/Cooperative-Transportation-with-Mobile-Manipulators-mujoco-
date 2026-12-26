"""Paper III-A: rigid-formation task allocation with local trajectory coefficient updates."""
import numpy as np

from ....kinematics import rpy_matrix, rpy_rotation_terms


def rotated_offset(eta, rate, acc, offset):
    arm = rpy_matrix(eta) @ offset
    T, dT = rpy_rotation_terms(eta, rate)
    omega = T @ rate
    velocity = np.cross(omega, arm)
    return arm, velocity, np.cross(T @ acc + dT @ rate, arm) + np.cross(omega, velocity)


class PaperAllocation:
    """(21), (23), (24) in common orientation axes, with all nodes read before update."""
    def __init__(self, reference, offsets, neighbors, leader, gain, basis_gain):
        self.reference, self.offsets = reference, np.asarray(offsets)
        self.neighbors, self.leader = neighbors, leader
        n = len(offsets)
        adjacency = np.zeros((n, n))
        for i, js in enumerate(neighbors):
            adjacency[i, list(js)] = 1.
        laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
        laplacian[leader, leader] += 1.
        self.k = (gain / np.linalg.solve(laplacian, np.ones(n)))[:, None]  # Lemma 1, kappa * P_i
        self.gamma_tr = basis_gain
        self.pose = np.tile(reference.home, (len(offsets), 1))
        self.pose[:, :3] += (rpy_matrix(reference.home[3:]) @ self.offsets.T).T
        self.theta = np.zeros((len(offsets), len(reference.basis(0.)[0]), 6))
        self.last_formation_error = np.zeros_like(self.pose)

    def step(self, time, dt):
        target, rate, acc = self.reference.sample_arrays(time)
        f, df, ddf = self.reference.basis(time)
        x = self.pose.copy()
        gamma = np.zeros_like(x)
        for i, neighbors in enumerate(self.neighbors):
            eta = target[3:] if i == self.leader else x[i, 3:]
            R = rpy_matrix(eta)
            for j in neighbors:
                gamma[i] += x[i] - x[j] - np.r_[R @ (self.offsets[i]-self.offsets[j]), np.zeros(3)]
            if i == self.leader:
                gamma[i] += x[i] - target - np.r_[R @ self.offsets[i], np.zeros(3)]
        self.last_formation_error = gamma.copy()
        dtheta = -self.gamma_tr * f[None, :, None] * gamma[:, None, :]  # (24)
        dtheta[self.leader] = 0.
        dx = -self.k * gamma + df @ self.theta + f @ dtheta
        dx[self.leader] = -self.k[self.leader] * gamma[self.leader] + rate
        zeros = np.zeros(3)
        for i in range(len(x)):
            pin = i == self.leader
            eta, omega_ref = (target[3:], rate[3:]) if pin else (x[i, 3:], dx[i, 3:])
            dx[i, :3] += rotated_offset(eta, omega_ref, zeros, self.offsets[i])[1]  # (23)
        dgamma = np.zeros_like(gamma)
        for i, neighbors in enumerate(self.neighbors):
            pin = i == self.leader
            eta, omega_ref = (target[3:], rate[3:]) if pin else (x[i, 3:], dx[i, 3:])
            for j in neighbors:
                v = rotated_offset(eta, omega_ref, zeros, self.offsets[i]-self.offsets[j])[1]
                dgamma[i] += dx[i] - dx[j] - np.r_[v, zeros]
            if pin:
                v = rotated_offset(eta, omega_ref, zeros, self.offsets[i])[1]
                dgamma[i] += dx[i] - rate - np.r_[v, zeros]
        ddtheta = -self.gamma_tr * (df[None, :, None]*gamma[:, None, :] + f[None, :, None]*dgamma[:, None, :])
        ddtheta[self.leader] = 0.
        ddx = -self.k * dgamma + ddf @ self.theta + 2. * df @ dtheta + f @ ddtheta
        ddx[self.leader] = -self.k[self.leader] * dgamma[self.leader] + acc
        for i in range(len(x)):
            eta, w, a = ((target[3:], rate[3:], acc[3:]) if i == self.leader else
                         (x[i, 3:], dx[i, 3:], ddx[i, 3:]))
            ddx[i, :3] += rotated_offset(eta, w, a, self.offsets[i])[2]
        self.pose += dt * dx
        self.theta += dt * dtheta
        return x, dx, ddx

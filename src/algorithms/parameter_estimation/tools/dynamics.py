"""Linear inertial parameterization of the reduced mobile manipulator."""
import mujoco as mj
import numpy as np

from ..tools.geometry import rz


ROBOT_GROUPS = ('chassis', 'wheels', 'arm_proximal', 'arm_distal')


def body_groups(model, robot):
    indices = [[] for _ in ROBOT_GROUPS]
    for body in np.flatnonzero((model.body_rootid == robot.body) & (model.body_mass > 0)):
        name = model.body(body).name.removeprefix(robot.tag)
        if 'wheel_' in name or '_roller_' in name:
            group = 1
        elif name in ('panda_link1', 'panda_link2', 'panda_link3', 'panda_link4'):
            group = 2
        elif name.startswith('panda_') and name != 'panda_link0':
            group = 3
        else:
            group = 0
        indices[group].append(body)
    if not all(indices):
        raise ValueError('Each robot must contain all four inertial groups')
    return [np.asarray(group) for group in indices]


def embedding(data, robot, heading):
    # [world x/y/yaw, seven joints, four wheels] from [body vx/vy/yaw rate, joints].
    matrix = np.zeros((14, 10))
    matrix[:3, :3] = rz(heading)
    matrix[3:10, 3:] = np.eye(7)
    matrix[10:, :3] = robot.k
    derivative = np.zeros_like(matrix)
    derivative[:2, :2] = data.qvel[robot.base_v[2]] * matrix[:2, [1, 0]] * [1., -1.]
    return matrix, derivative


class RobotRegressor:
    def __init__(self, nominal, nominal_data, robot, *, groups=None):
        self.model = nominal
        self.gravity_W = nominal.opt.gravity.copy()
        self.data = nominal_data
        self.robot = robot
        self.groups = body_groups(nominal, robot) if groups is None else groups
        self.bodies = np.concatenate(self.groups)
        self.group_starts = np.r_[0, np.cumsum([len(ids) for ids in self.groups])[:-1]]
        self.rows = np.r_[robot.base_v, robot.arm_v, robot.wheel_v]
        self.masses = nominal.body_mass[self.bodies, None].copy()
        self.inertias = nominal.body_inertia[self.bodies, None, :].copy()
        self.jp = np.empty((3, nominal.nv))
        self.jr = np.empty_like(self.jp)
        self.jp_dot = np.empty_like(self.jp)
        self.jr_dot = np.empty_like(self.jp)
        self.j = np.empty((len(self.bodies), 6, 10))
        self.acc = np.empty((len(self.bodies), 6))
        self.omega = np.empty((len(self.bodies), 3))

    def evaluate(self, heading, reference, reference_acc):
        model, data, robot = self.model, self.data, self.robot
        embed, derivative = embedding(data, robot, heading)
        generalized_reference = embed @ reference
        generalized_acc = embed @ reference_acc + derivative @ reference
        measured_velocity = data.qvel
        for i, body in enumerate(self.bodies):
            point = data.xipos[body]
            mj.mj_jac(model, data, self.jp, self.jr, point, body)
            mj.mj_jacDot(model, data, self.jp_dot, self.jr_dot, point, body)
            jp = self.jp[:, self.rows]
            jr = self.jr[:, self.rows]
            self.j[i, :3] = jp @ embed
            self.j[i, 3:] = jr @ embed
            self.acc[i, :3] = jp @ generalized_acc + self.jp_dot[:, self.rows] @ generalized_reference
            self.acc[i, 3:] = jr @ generalized_acc + self.jr_dot[:, self.rows] @ generalized_reference
            self.omega[i] = self.jr @ measured_velocity
        orientation = data.ximat[self.bodies].reshape(-1, 3, 3)
        inertia_world = (orientation * self.inertias) @ orientation.transpose(0, 2, 1)
        force = self.masses * (self.acc[:, :3] - model.opt.gravity)
        omega_reference = self.j[:, 3:] @ reference
        moment = ((inertia_world @ self.acc[:, 3:, None])[..., 0]+
                  np.cross(self.omega, (inertia_world @ omega_reference[..., None])[..., 0]))
        body_columns = (self.j.transpose(0, 2, 1) @ np.c_[force, moment][..., None])[..., 0]
        columns = np.add.reduceat(body_columns, self.group_starts, axis=0).T
        known = embed.T @ (model.dof_armature[self.rows] * generalized_acc)
        return columns, known

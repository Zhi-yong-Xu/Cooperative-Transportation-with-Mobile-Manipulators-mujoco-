"""Paper collision-avoidance task and dynamic-surface filter.

Each robot's generalized coordinates are [planar base coordinates, 7 arm
coordinates].  The caller supplies the map from those controller coordinates
to MuJoCo's generalized velocities (body-frame planar base for both schemes).
"""
from copy import copy

import mujoco as mj
import numpy as np


class ClearanceTask:
    """Minimum-clearance CA task from the pasted paper subsection.

    MuJoCo's native collision engine is used in a separate MjModel/MjData with a
    fixed positive-distance contact shell.  Collision masks and exclusions
    are unchanged.  This is important for mesh pairs: mj_geomDistance can
    return zero with a nonzero closest-point segment for some mesh pairs.
    """

    def __init__(self, model, robots, params):
        self.enabled = params['enabled']  # False: identical plant/distance audit, no CA reference
        self.m = model
        self.robots = tuple(robots)
        self.n = len(self.robots)
        self.columns = np.stack([np.asarray(r.columns, dtype=int) for r in self.robots])
        self.ndof = self.columns.shape[1]
        if self.ndof != 10:
            raise ValueError(f'Expected 3 planar-base and 7 arm coordinates, got {self.ndof}')

        (self.safe_m, self.delta, self.gain, self.k1, self.k2, self.alpha, self.beta) = (
            float(params[k]) for k in ('safe_m', 'activation_m', 'gain', 'filter_k1',
                                       'filter_k2', 'filter_alpha', 'filter_beta'))
        if (not all(np.isfinite(v) and v > 0 for v in
                    (self.safe_m, self.delta, self.gain, self.k1, self.k2,
                     self.alpha, self.beta))
                or not self.alpha < 1 < self.beta):
            raise ValueError('Invalid CA distances, gains or dynamic-surface exponents')
        pair_safe = params.get('pair_safe_m', {})
        pair_activation = params.get('pair_activation_m', {})
        if not isinstance(pair_safe, dict) or not isinstance(pair_activation, dict):
            raise ValueError('pair_safe_m and pair_activation_m must be mappings')
        self._pair_safe = {
            'default': self.safe_m,
            'self_arm': float(pair_safe.get('self_arm', self.safe_m)),
            'base_arm': float(pair_safe.get('base_arm', self.safe_m)),
            'payload': float(pair_safe.get('payload', self.safe_m)),
            'robot_robot': float(pair_safe.get('robot_robot', self.safe_m)),
        }
        self._pair_activation = {
            'default': self.delta,
            'self_arm': float(pair_activation.get('self_arm', self.delta)),
            'base_arm': float(pair_activation.get('base_arm', self.delta)),
            'payload': float(pair_activation.get('payload', self.delta)),
            'robot_robot': float(pair_activation.get('robot_robot', self.delta)),
        }
        if (not all(np.isfinite(v) and v > 0 for v in
                    (*self._pair_safe.values(), *self._pair_activation.values()))):
            raise ValueError('Pair-specific CA distances and activation bands must be positive')

        self.roots = np.array([model.body(f'robot{i + 1}/base_footprint').id
                               for i in range(self.n)], dtype=int)
        geom_bodies = model.geom_bodyid.astype(int)
        body_roots = model.body_rootid[geom_bodies]
        self.owner = np.full(model.ngeom, -1, dtype=int)
        for i, root in enumerate(self.roots):
            self.owner[body_roots == root] = i
        # Native mask, parent/weld and explicit grasp exclusions are identical
        # in the physical and distance-only models. Only rollers may touch the floor.
        self.ground = model.geom('ground').id
        names = [model.body(int(b)).name for b in geom_bodies]
        self.safe = np.full((model.ngeom, model.ngeom), self._pair_safe['default'])
        self.activation_band = np.full((model.ngeom, model.ngeom), self._pair_activation['default'])
        self.task_pair = np.ones_like(self.safe, dtype=bool)
        payload_body = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, 'grasped_object'))

        def is_base_body(body_name):
            local = body_name.rsplit('/', 1)[-1]
            return local in {'base', 'base_footprint'}

        def category(g0, g1):
            b0, b1 = int(geom_bodies[g0]), int(geom_bodies[g1])
            o0, o1 = int(self.owner[g0]), int(self.owner[g1])
            if b0 == payload_body or b1 == payload_body:
                return 'payload'
            if o0 >= 0 and o0 == o1:
                n0, n1 = names[g0], names[g1]
                if is_base_body(n0) != is_base_body(n1):
                    return 'base_arm'
                return 'self_arm'
            if o0 >= 0 and o1 >= 0 and o0 != o1:
                return 'robot_robot'
            return 'default'

        # The paper allows d_safe to be pair dependent.  Build that matrix
        # before adding the distance-query shell instead of forcing one global
        # value on mechanically different pairs.
        for g0 in range(model.ngeom):
            for g1 in range(g0, model.ngeom):
                key = category(g0, g1)
                self.safe[g0, g1] = self.safe[g1, g0] = self._pair_safe[key]
                self.activation_band[g0, g1] = self.activation_band[g1, g0] = self._pair_activation[key]

        hub_gap = float(params['wheel_ground_safe_m'])
        finger_gap = float(params['finger_closure_safe_m'])
        if not (0 < hub_gap <= self._pair_safe['default'] and
                0 < finger_gap <= self._pair_safe['default']):
            raise ValueError('wheel_ground_safe_m and finger_closure_safe_m must lie in (0, safe_m]')
        for g, name in enumerate(names):
            if '_roller_' in name or '_wheel_' in name:
                # The floor is the support surface, not a CA obstacle.  Its
                # native contact remains in MuJoCo; excluding it here avoids
                # the wheel preload monopolizing the minimum-rho task.
                self.safe[g, self.ground] = self.safe[self.ground, g] = -np.inf
                self.activation_band[g, self.ground] = self.activation_band[self.ground, g] = self._pair_activation['default']
        for i in range(self.n):
            # Independently servoed fingers close to a millimetric aperture;
            # audit their actual gap rather than exempting them from collision.
            left, right = [np.flatnonzero(geom_bodies == model.body(
                f'robot{i+1}/panda_{side}finger').id) for side in ('left', 'right')]
            self.safe[np.ix_(left, right)] = self.safe[np.ix_(right, left)] = finger_gap
            self.activation_band[np.ix_(left, right)] = self.activation_band[np.ix_(right, left)] = self._pair_activation['default']
            # Finger closure has its own actuator and is absent from the 10-DOF
            # base/arm CA task, so this pair cannot produce a CA gradient.
            self.task_pair[np.ix_(left, right)] = False
            self.task_pair[np.ix_(right, left)] = False
        self.shell = self.safe + self.activation_band
        self._query_model = copy(model)
        finite_shell = np.where(np.isfinite(self.shell), np.maximum(self.shell, 0.), 0.)
        geom_shell = np.maximum(finite_shell.max(axis=0), finite_shell.max(axis=1))
        self._query_model.geom_margin[:] = np.maximum(model.geom_margin, geom_shell / 2.)
        self._shadow = mj.MjData(self._query_model)
        self._jac = np.zeros((3, model.nv))
        self.xi = np.zeros((self.n, self.ndof))
        self.margin = np.full(self.n, self.delta)
        self.margin_is_lower_bound = np.ones(self.n, dtype=bool)
        self.gradient = np.zeros_like(self.xi)
        self.gradient_rate = np.zeros_like(self.xi)
        self.activation_gradient_rate = np.zeros_like(self.xi)
        self.activation = np.zeros(self.n)
        self.active_pair = np.full((self.n, 2), -1, dtype=int)
        self.active_points = np.full((self.n, 6), np.nan)

    def evaluate(self, data, coordinate_maps):
        maps = np.asarray(coordinate_maps)
        if maps.shape != (self.n, self.ndof, self.ndof):
            raise ValueError('Expected one generalized-velocity map per robot')
        m, d = self._query_model, self._shadow
        d.qpos[:] = data.qpos
        mj.mj_kinematics(m, d)
        mj.mj_collision(m, d)
        c = d.contact
        a, b = c.geom.T
        safe = self.safe[a, b]
        dist = c.dist
        margins = dist - safe
        finite = np.isfinite(safe) & self.task_pair[a, b]
        self.margin.fill(self.delta)
        self.margin_is_lower_bound.fill(True)
        self.gradient.fill(0.)
        self.active_pair.fill(-1)
        self.active_points.fill(np.nan)
        self.activation.fill(0.)
        for i in range(self.n):
            # Different pair classes have different activation bands. Compare
            # relative clearance so an inactive narrow band cannot mask danger.
            ids = np.flatnonzero(((self.owner[a] == i) | (self.owner[b] == i)) & finite)
            if not len(ids):
                continue  # no pair reached the positive-distance query shell
            normalized_margin = margins[ids] / self.activation_band[a[ids], b[ids]]
            k = ids[np.argmin(normalized_margin)]
            self.margin[i], self.margin_is_lower_bound[i] = margins[k], False
            self.active_pair[i] = np.sort([a[k], b[k]])
            self.activation[i] = np.clip(
                1. - self.margin[i] / self.activation_band[a[k], b[k]], 0., 1.)
            # Contact normal points from geom1 to geom2. Each witness is half
            # the signed distance from the reported midpoint.
            n = -c.frame[k, :3]
            pa = c.pos[k] + .5 * dist[k] * n
            pb = c.pos[k] - .5 * dist[k] * n
            self.active_points[i] = np.r_[pa, pb]
            for g, point, sign in ((a[k], pa, 1.), (b[k], pb, -1.)):
                if self.owner[g] == i:
                    mj.mj_jac(self.m, data, self._jac, None, point, self.m.geom_bodyid[g])
                    self.gradient[i] += sign * n @ self._jac[:, self.columns[i]] @ maps[i]
        return self.gain * self.activation[:, None] * self.gradient

    def step(self, data, dt, coordinate_maps):
        previous_gradient = self.gradient.copy()
        previous_task_gradient = self.activation[:, None] * self.gradient
        previous_pair = self.active_pair.copy()
        reference = self.evaluate(data, coordinate_maps)
        current_task_gradient = self.activation[:, None] * self.gradient
        self.activation_gradient_rate.fill(0.)
        same_pair = ((self.active_pair >= 0).all(axis=1)
                     & np.all(self.active_pair == previous_pair, axis=1))
        self.activation_gradient_rate[same_pair] = (
            current_task_gradient[same_pair] - previous_task_gradient[same_pair]) / float(dt)
        # Retain the historical raw-gradient rate for diagnostics; controllers
        # use the derivative of the actual gated null-space row above.
        self.gradient_rate = (self.gradient - previous_gradient) / float(dt)
        error = self.xi - reference
        filtered_rate = (-self.k1 * np.sign(error) * np.abs(error) ** self.alpha
                         - self.k2 * np.sign(error) * np.abs(error) ** self.beta)
        velocity = self.xi.copy()
        self.xi += float(dt) * filtered_rate
        if not self.enabled:
            return np.zeros_like(velocity), np.zeros_like(filtered_rate)
        return velocity, filtered_rate

    def diagnostics(self):
        return dict(ca_margin_m=self.margin.copy(),
                    ca_margin_is_lower_bound=self.margin_is_lower_bound.copy(),
                    ca_active_geoms=self.active_pair.copy(),
                    ca_active_points=self.active_points.copy(),
                    ca_activation=self.activation.copy(), ca_gradient=self.gradient.copy(),
                    ca_activation_gradient_rate=self.activation_gradient_rate.copy())


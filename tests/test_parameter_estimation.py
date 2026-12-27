"""Tests for the independent Ren paper-law controller and Mecanum port."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.algorithms.parameter_estimation.controllers.paper import (
    damped_inverse, gradients, internal_wrench_regressor, rigid_inertia_wrist_prior, robust_gain, tool_regressor)
from src.algorithms.parameter_estimation.tools.paper_dynamics import rigid_reference_regressor
from src.algorithms.parameter_estimation.observers.paper import PaperAllocation
from src.trajectories.shared_transport import PaperTrajectory
from src.algorithms.parameter_estimation.tools.geometry import rz
from src.algorithms.parameter_estimation.tools.dynamics import embedding
from src.config import ROOT, load_config
from src.simulation import Simulator


class ParameterEstimationTests(unittest.TestCase):
    def test_logged_payload_gravity_is_the_static_part_of_the_estimated_effort(self):
        alg = Simulator(load_config(ROOT/'config/parameter_estimation.yaml')).algorithm
        alg.before_step(0)
        for i, (robot, node) in enumerate(zip(alg.robots, alg.nodes)):
            state = robot.read_state(read_weld=False)
            J = node.robot_regressor.wrist_kinematics(state.heading)[0]
            Yg = rigid_reference_regressor(state.rotation, np.zeros(6), np.zeros(6),
                                           node.robot_regressor.gravity_W, np.zeros(6))
            expected = node.share * J.T @ Yg @ alg.sample['dynamic_theta'][i, 80:]
            np.testing.assert_allclose(alg.sample['payload_gravity_effort'][i], expected, atol=1.e-12)

    def test_eq18_local_reference_rates_and_frame(self):
        from src.algorithms.parameter_estimation.controllers.paper import ee_reference_frame
        from src.kinematics import rpy_chart, rpy_matrix
        x = np.arange(6)*.08; v = np.linspace(-.4,.7,6); a = np.linspace(.7,-.3,6)
        G = rpy_matrix([.4,-.3,.7]); h = 2.e-4
        def pose(t):
            q = x+t*v+t*t*a/2
            return np.r_[q[:3], rpy_chart(rpy_matrix(q[3:]) @ G)[0]]
        q,dq,ddq = ee_reference_frame(x,v,a,G,pose(0)[3:])
        np.testing.assert_allclose(q,pose(0),atol=1.e-12)
        np.testing.assert_allclose(dq,(pose(h)-pose(-h))/(2*h),atol=1.e-7)
        np.testing.assert_allclose(ddq,(pose(h)-2*pose(0)+pose(-h))/h**2,atol=1.e-7)
        sim = Simulator(load_config(ROOT/'config/parameter_estimation.yaml')).algorithm
        sim.before_step(0)
        for i,r in enumerate(sim.robots):
            st=r.read_state(read_weld=False)
            np.testing.assert_allclose(rpy_matrix(sim.sample['observed_ee'][i,3:]),st.rotation,atol=1.e-9)
            np.testing.assert_allclose(rpy_matrix(sim.sample['desired_ee'][i,3:]),
                                       rpy_matrix(sim.trajectory.sample(0.).x_W[3:])@sim.nodes[i].grasp_rotation,atol=1.e-9)

    def test_equations_42_and_43(self):
        Yd = np.array([[1., 2.], [3., 4.]])
        Yk = np.array([[.3, .7], [.8, .2]])
        s, e = np.array([-.3, .8]), np.array([.2, -.1])
        gain_d, gain_k, ko = np.array([1., .7]), np.array([.2, .4]), np.array([2., 3.])
        dd, dk = gradients(Yd, s, gain_d, Yk, e, 10., gain_k, ko)
        np.testing.assert_allclose(dd, -np.diag(gain_d) @ Yd.T @ s)
        np.testing.assert_allclose(dk, -10. * np.diag(gain_k) @ Yk.T @ np.diag(ko) @ e)

    def test_formal_network_matches_paper_directed_edges(self):
        cfg = load_config(ROOT / 'config' / 'parameter_estimation.yaml', viewer=False, plots=False)
        self.assertEqual(Simulator(cfg).algorithm.neighbors, [(), (0, 2), (1,), (0,)])

    def test_allocation_acceleration_on_shared_reference(self):
        ref = PaperTrajectory(dict(duration=30., height_scale=1.5), [1., 2., .65, 0., 0., 0.])
        t, dt = 2., 1e-6

        def network():
            return PaperAllocation(ref, [[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0]],
                                   [[], [0, 2], [1], [0]], 0, 8., .5)

        net, altered = network(), network()
        np.testing.assert_allclose(net.k[:, 0], 8. / np.array([1., 3., 4., 2.]))
        net.step(t-dt, dt)
        altered.step(t-dt, dt)
        altered.pose[0, 0] += .04  # R3 is not a neighbor of R1.
        baseline, changed = net.step(t, dt), altered.step(t, dt)
        for plain, changed_value in zip(baseline[:2], changed[:2]):
            np.testing.assert_allclose(plain[2], changed_value[2], atol=1e-14)
        self.assertGreater(np.linalg.norm(baseline[1][1] - changed[1][1]), .01)  # R2 hears R1
        np.testing.assert_array_equal(altered.theta[0], 0.)
        self.assertGreater(np.linalg.norm(altered.theta[1]), 0.)
        _, next_rate, _ = net.step(t+dt, dt)
        np.testing.assert_allclose((next_rate - baseline[1])/dt, baseline[2], atol=2e-5)
        _, altered_next_rate, _ = altered.step(t+dt, dt)
        np.testing.assert_allclose((altered_next_rate - changed[1])/dt, changed[2], atol=2e-5)

    def test_scaled_home_matches_allocation_initial_pose(self):
        cfg = load_config(ROOT / 'config' / 'parameter_estimation.yaml',
                          viewer=False, plots=False, duration=.001)
        sim = Simulator(cfg)
        self.assertAlmostEqual(sim.algorithm.payload.read_state().position[2], .65)
        self.assertAlmostEqual(sim.algorithm.trajectory.sample(0.).x_W[2], .975)
        np.testing.assert_allclose(sim.algorithm.allocator.pose[:, 2], .975)

    def test_eq33_carries_neighbor_integral_into_next_reference(self):
        cfg = load_config(ROOT / 'config' / 'parameter_estimation.yaml', viewer=False, plots=False)
        alg = Simulator(cfg).algorithm
        alg.nodes[0].xo[0] += .04  # local perturbation visible to R2, not R3
        for step in range(2):
            integral = np.stack([n.integral.copy() for n in alg.nodes])
            alg.before_step(step)
            errors = alg.sample['observed_ee'] - alg.sample['desired_ee']
            coupling = np.stack([sum((errors[i] - errors[j] for j in neighbors), np.zeros(6))
                                 for i, neighbors in enumerate(alg.neighbors)]) * alg.coupling_gain
            np.testing.assert_allclose(alg.sample['primary_task_error'], errors + integral, atol=1e-12)
            np.testing.assert_allclose([n.integral for n in alg.nodes], integral + alg.context.dt * coupling,
                                       atol=1e-12)
            self.assertGreater(abs(alg.nodes[1].integral[0]), 1e-8)
            mujoco.mj_step(alg.model, alg.data)

    def test_inactive_ca_keeps_single_damped_base_projection_eq35(self):
        cfg = load_config(ROOT / 'config' / 'parameter_estimation.yaml', viewer=False, plots=False)
        # Exercise a region where the damped N demonstrably differs from N squared.
        cfg['parameter_estimation'].update(delta=1., lambda_max=.5)
        a = Simulator(cfg).algorithm
        n = a.nodes[0]
        state = a.robots[0].read_state(read_weld=False)
        obs = n.observe(state)
        J = obs.jacobian
        P, _ = damped_inverse(J, obs.jacobian_rate, .5, 1.)
        N = np.eye(10) - P @ J
        Js = np.zeros((3, 10))
        Js[:, :3] = rz(state.heading)
        B, _ = damped_inverse(Js @ N, np.zeros((3, 10)), .5, 1.)
        ref = n.xo.copy(); rate = np.array([.2, -.1, 0., 0., 0., .1])
        qr, _ = n.motion(state, ref, rate, np.zeros(6), obs, np.zeros(6), np.zeros(6), a.context.dt)
        err = np.r_[state.base_position[:2], state.heading] - ref[[0, 1, 5]] - n.base_bias
        w = rate[[0, 1, 5]] - n.settings['subtask_gain'] * err
        qb = N @ B @ (w - Js @ P @ rate)
        self.assertGreater(np.linalg.norm(qb-N@qb), 1e-5)
        np.testing.assert_allclose(qr, P @ rate + qb, atol=1e-12)

    def test_changing_inactive_witness_cannot_block_base_tracking(self):
        cfg = load_config(ROOT / 'config' / 'parameter_estimation.yaml', viewer=False, plots=False)
        alg = Simulator(cfg).algorithm
        original = alg.clearance.step
        velocity = np.arange(10.) * .01
        def residual(data, dt, maps):
            original(data, dt, maps)
            alg.clearance.activation[:] = 0.
            alg.clearance.gradient[:] = np.eye(10)[0]
            return np.tile(velocity, (4, 1)), np.zeros((4, 10))
        # A decaying CA filter output can persist when the new nearest pair
        # is outside the activation band. It cannot claim that pair's axis.
        n = alg.nodes[0]
        with patch.object(alg.clearance, 'step', side_effect=residual), \
             patch.object(n, 'motion', wraps=n.motion) as motion:
            alg.before_step(0)
        args = motion.call_args.args
        np.testing.assert_array_equal(args[10], np.zeros(10))
        J = args[4].jacobian
        n.integral[:] = 0.
        v0, _ = n.motion(*args[:8])
        n.integral[:] = 0.
        v1, _ = n.motion(*args)
        np.testing.assert_allclose(v1 - v0, (np.eye(10) - np.linalg.pinv(J) @ J) @ velocity, atol=1e-11)

    def test_non_neighbor_pose_reaches_acceleration_only_via_neighbor_derivatives(self):
        cfg = load_config(ROOT / 'config' / 'parameter_estimation.yaml', viewer=False, plots=False)
        normal, altered = Simulator(cfg).algorithm, Simulator(cfg).algorithm
        altered.allocator.pose[0, 0] += .02
        altered.nodes[0].xo[0] -= .01
        normal.before_step(0)
        altered.before_step(0)
        u, v = normal.sample['requested'], altered.sample['requested']
        np.testing.assert_array_equal(normal.nodes[2].primary_error, altered.nodes[2].primary_error)
        np.testing.assert_array_equal(normal.nodes[2].sliding, altered.nodes[2].sliding)
        self.assertGreater(np.linalg.norm(u[2]-v[2]), .01)  # derivative from R2
        self.assertGreater(np.linalg.norm(u[1]-v[1]), .01)

    def test_exact_pseudoinverse_rate_handles_full_and_rank_deficient_tasks(self):
        from src.kinematics import pseudoinverse_rate
        rng = np.random.default_rng(12)
        J = rng.normal(size=(6, 10))
        dJ = rng.normal(size=(6, 10))
        P, Pdot = pseudoinverse_rate(J, dJ)
        eps = 1e-6
        np.testing.assert_allclose(Pdot,
            (pseudoinverse_rate(J + eps*dJ, np.zeros_like(dJ))[0]
             - pseudoinverse_rate(J - eps*dJ, np.zeros_like(dJ))[0]) / (2*eps),
            rtol=2e-6, atol=2e-7)
        rank_deficient = J.copy()
        rank_deficient[-1] = rank_deficient[0] + rank_deficient[1]
        P, Pdot = pseudoinverse_rate(rank_deficient, dJ)
        self.assertTrue(np.isfinite(P).all())
        self.assertTrue(np.isfinite(Pdot).all())
        np.testing.assert_allclose(rank_deficient @ P @ rank_deficient, rank_deficient, atol=1e-10)

    def test_robust_gain_and_analytic_damped_inverse(self):
        rng = np.random.default_rng(42)
        Yk = rng.normal(size=(6, 4))
        for value, divisor in [(.25, .25), (.5, .25), (2., 4.)]:
            slide = np.zeros(6); slide[0] = value
            self.assertAlmostEqual(robust_gain(slide, Yk, 2., .25), 2.*np.linalg.norm(Yk)/divisor)
        J = rng.normal(size=(3, 10)) * np.array([1., .04, 0.])[:, None]
        dJ = rng.normal(size=(3, 10))
        h = 1e-6
        for damping in ((.15, .08), (.21, .1)):
            P, Pdot = damped_inverse(J, dJ, *damping)
            plus = damped_inverse(J+h*dJ, dJ, *damping)[0]
            minus = damped_inverse(J-h*dJ, dJ, *damping)[0]
            np.testing.assert_allclose(Pdot, (plus-minus)/(2*h), rtol=1e-7, atol=1e-7)
        self.assertTrue(np.isfinite(P).all())

    def test_wrist_and_payload_regressor_in_wrist_coordinates(self):
        from src.algorithms.parameter_estimation.tools.geometry import shift
        sim = Simulator(load_config(ROOT / 'config' / 'parameter_estimation.yaml', viewer=False, plots=False))
        a, m, d = sim.algorithm, sim.model, sim.data
        node, robot = a.nodes[0], a.robots[0]
        rng = np.random.default_rng(45)
        d.qvel[robot.base_v] = rng.normal(size=3)*.2
        d.qvel[robot.arm_v] = rng.normal(size=7)*.4
        q0 = d.qpos.copy()

        def at(t):
            d.qpos[:] = q0
            mujoco.mj_integratePos(m, d.qpos, d.qvel, t)
            d.time = 1. + t
            mujoco.mj_forward(m, d)
            state = robot.read_state(read_weld=False)
            return state, node.observe(state)

        state, obs = at(0.)
        np.testing.assert_allclose(obs.nominal_jacobian, state.jacobian, atol=1e-12)
        geometric_slide = tool_regressor(obs.nominal_jacobian, state.rotation, state.velocity)
        full = shift(state.rotation @ node.theta_k) @ state.jacobian @ state.velocity
        np.testing.assert_allclose(geometric_slide @ np.r_[1.,node.theta_k], full)
        h = 1e-5
        _, left = at(-h)
        _, right = at(h)
        np.testing.assert_allclose((right.nominal_jacobian-left.nominal_jacobian)/(2*h),
                                   obs.nominal_jacobian_rate, atol=1e-8)
        # Change the point/frame of the inertial basis, not the generalized torque.
        p = a.context.offsets[0]
        r = -obs.object_rotation @ p
        J_e, dJ_e = obs.nominal_jacobian, obs.nominal_jacobian_rate
        J_o = shift(r) @ J_e
        dJ_o = shift(r) @ dJ_e
        from src.algorithms.parameter_estimation.tools.geometry import skew
        dJ_o[:3] -= skew(np.cross((J_e @ state.velocity)[3:], r)) @ J_e[3:]
        v, acc = rng.normal(size=(2, 10))
        g = node.robot_regressor.gravity_W
        def effort(R, J, dJ, theta):
            return J.T @ rigid_reference_regressor(R, J @ state.velocity, J @ acc + dJ @ v, g, J @ v) @ theta
        theta_o = np.array([8., .3, -.2, .4, 2.67, 2.67, 5.33, .01, -.1, .2])
        theta_e = rigid_inertia_wrist_prior(theta_o, p, node.grasp_rotation)
        np.testing.assert_allclose(effort(state.rotation, J_e, dJ_e, theta_e),
                                   effort(obs.object_rotation, J_o, dJ_o, theta_o), atol=1e-10)
        np.testing.assert_allclose((right.jacobian-left.jacobian)/(2*h), obs.jacobian_rate, atol=1e-8)

    def test_rigid_regressor_preserves_inertial_power_identity(self):
        from scipy.spatial.transform import Rotation
        from src.algorithms.parameter_estimation.tools.inertia import INERTIA_BASIS
        rng = np.random.default_rng(33)
        theta = np.array([2., .2, -.1, .3, 1., 1.5, 2., .02, -.03, .01])
        inertia = np.zeros((6, 6))
        inertia[:3, :3] = theta[0] * np.eye(3)
        h = theta[1:4]
        S = np.array([[0., -h[2], h[1]], [h[2], 0., -h[0]], [-h[1], h[0], 0.]])
        inertia[:3, 3:], inertia[3:, :3] = -S, S
        for value, basis in zip(theta[4:], INERTIA_BASIS, strict=True):
            inertia[3:, 3:] += value * basis
        eps = 1e-6
        for _ in range(8):
            actual = rng.normal(size=6)
            reference = rng.normal(size=6)
            def energy(t):
                R = Rotation.from_rotvec(actual[3:] * t).as_matrix()
                body_reference = np.r_[R.T @ reference[:3], R.T @ reference[3:]]
                return .5 * body_reference @ inertia @ body_reference
            denergy = (energy(eps) - energy(-eps)) / (2. * eps)
            power = reference @ rigid_reference_regressor(
                np.eye(3), actual, np.zeros(6), np.zeros(3), reference) @ theta
            self.assertAlmostEqual(denergy, power, delta=2e-7)

    def test_body_regressor_matches_nominal_inverse_dynamics_at_actual_reference(self):
        cfg = load_config(ROOT / 'config' / 'parameter_estimation.yaml', viewer=False, plots=False)
        sim = Simulator(cfg)
        node = sim.algorithm.nodes[0]
        reg = node.robot_regressor
        m, d = reg.model, reg.data
        np.testing.assert_allclose(m.body_mass[reg.known_dynamics.bodies],
                                   sim.model.body_mass[reg.known_dynamics.bodies])
        np.testing.assert_allclose(m.body_inertia[reg.known_dynamics.bodies],
                                   sim.model.body_inertia[reg.known_dynamics.bodies])
        d.qpos[:] = sim.data.qpos
        mj = mujoco
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_comVel(m, d)
        heading = sim.algorithm.robots[0].read_state(read_weld=False).heading
        rng = np.random.default_rng(42)
        rne = np.empty(m.nv)
        self.assertFalse(np.allclose(node.theta_d[:80], reg.theta_nominal))
        for _ in range(8):
            actual, reference_acc = rng.normal(size=(2, 10))
            reference = actual  # RNE returns C(q,v)v, not C(q,v)r for r != v.
            E, _ = embedding(d, reg.robot, heading)
            d.qvel[:] = 0.
            d.qvel[reg.rows] = E @ actual
            mj.mj_comVel(m, d)
            E, E_dot = embedding(d, reg.robot, heading)
            d.qacc[:] = 0.
            d.qacc[reg.rows] = E @ reference_acc + E_dot @ reference
            mj.mj_rne(m, d, 1, rne)
            expected = E.T @ (rne + m.dof_armature * d.qacc)[reg.rows]
            d.qacc[:] = np.nan  # Controller regressor must not read measured acceleration.
            Y, known = reg.evaluate(heading, reference, reference_acc)
            self.assertEqual(Y.shape, (10, 80))
            np.testing.assert_array_equal(Y[3:, :10], 0.)
            np.testing.assert_allclose(Y @ reg.theta_nominal + known, expected, atol=2e-9)

    def test_physical_inertias_close_gravity_and_chassis_acceleration(self):
        from src.algorithms.parameter_estimation.tools.paper_dynamics import body_parameters
        sim = Simulator(load_config(ROOT / 'config' / 'parameter_estimation.yaml'))
        m, d = sim.model, sim.data
        for node in sim.algorithm.nodes:
            reg, robot = node.robot_regressor, node.robot_regressor.robot
            state = robot.read_state(read_weld=False)
            chassis = reg.unknown_bodies[:-7]
            R = d.xmat[robot.body].reshape(3, 3)
            transforms = (R.T @ d.xmat[chassis].reshape(-1, 3, 3), (d.xpos[chassis]-d.xpos[robot.body]) @ R)
            theta = np.r_[body_parameters(m, chassis, transforms=transforms).reshape(-1, 10).sum(0),
                          body_parameters(m, reg.frames[1:])]
            self.assertFalse(np.allclose(reg.theta_nominal, theta))
            E, _ = embedding(d, robot, state.heading)
            for acc in (np.zeros(10), np.r_[1., np.zeros(9)]):
                d.qacc[:] = 0.
                d.qacc[reg.rows] = E @ acc
                rne = np.empty(m.nv)
                mujoco.mj_rne(m, d, 1, rne)
                exact = E.T @ (rne+m.dof_armature*d.qacc)[reg.rows]
                Y, known = reg.evaluate(state.heading, np.zeros(10), acc)
                np.testing.assert_allclose(Y @ theta + known, exact, atol=2e-9, rtol=0.)

    def test_reduced_metric_power_at_distinct_actual_and_reference_velocities(self):
        sim = Simulator(load_config(ROOT / 'config' / 'parameter_estimation.yaml'))
        reg = sim.algorithm.nodes[0].robot_regressor
        robot, m, d = reg.robot, reg.model, reg.data
        q0 = sim.data.qpos.copy()
        rng = np.random.default_rng(19)
        def heading():
            return np.arctan2(d.xmat[robot.body, 3], d.xmat[robot.body, 0])
        for _ in range(5):
            actual, ref = rng.normal(size=(2, 10))
            d.qpos[:] = q0
            mujoco.mj_kinematics(m, d)
            E, _ = embedding(d, robot, heading())
            v = np.zeros(m.nv)
            v[reg.rows] = E @ actual
            def energy(t):
                d.qpos[:], d.qvel[:] = q0, v
                mujoco.mj_integratePos(m, d.qpos, v, t)
                mujoco.mj_forward(m, d)
                E, _ = embedding(d, robot, heading())
                w = np.zeros(m.nv)
                w[reg.rows] = E @ ref
                Mw = np.empty_like(w)
                mujoco.mj_mulM(m, d, Mw, w)
                return .5 * w @ Mw
            h = 1e-5
            dT = (energy(h) - energy(-h)) / (2*h)
            energy(0.)
            zero = np.zeros(10)
            Y, known = reg.evaluate(heading(), ref, zero)
            G, known_g = reg.evaluate(heading(), zero, zero)
            self.assertAlmostEqual(ref @ ((Y-G) @ reg.theta_nominal + known-known_g), dT, delta=2e-6)

    def test_eq41_uses_estimated_jacobian_on_both_sides(self):
        cfg = load_config(ROOT / 'config' / 'parameter_estimation.yaml')
        cfg['parameter_estimation']['theta_k_initial_m'] = [.04, -.03, .02]
        alg = Simulator(cfg).algorithm
        # Read the same encoder state and pre-update kinematic estimate as the controller.
        jac = [node.observe(robot.read_state(read_weld=False))
               for node, robot in zip(alg.nodes, alg.robots, strict=True)]
        alg.before_step(0)
        gap = []
        for i, obs in enumerate(jac):
            node = alg.nodes[i]
            task_effort = node.ks * (obs.jacobian @ node.sliding)
            feedback = obs.jacobian.T @ task_effort
            expected = node.dynamic_model_torque + node.internal_torque - feedback - node.kv * node.sliding
            np.testing.assert_allclose(alg.sample['requested'][i], expected, atol=1.e-10, rtol=0.)
            gap.append(np.linalg.norm(feedback - obs.nominal_jacobian.T @ task_effort))
        self.assertGreater(max(gap), 1.e-4)

    def test_internal_feedforward_and_update_for_zero_and_nonzero_targets(self):
        for expected in (False, True):
            cfg = load_config(ROOT / 'config' / 'parameter_estimation.yaml', viewer=False, plots=False)
            if expected:
                cfg['parameter_estimation']['internal_wrench_target_object'] = [
                    [0, 2, 0, 0, 0, 0], [0]*6, [0, -2, 0, 0, 0, 0], [0]*6]
            sim = Simulator(cfg)
            a = sim.algorithm
            initial = [n.theta_id.copy() for n in a.nodes]
            a.before_step(0)
            updated = []
            for i, (node, robot, theta) in enumerate(zip(a.nodes, a.robots, initial, strict=True)):
                state = robot.read_state(read_weld=False)
                F = node.internal_target_W
                J_e = state.jacobian
                Y = internal_wrench_regressor(J_e, state.rotation, F)
                torque = J_e.T @ np.r_[F[:3], F[3:] + np.cross(state.rotation @ theta, F[:3])]
                rate = -node.gamma_id * (Y[:, 1:].T @ node.sliding)
                np.testing.assert_allclose(node.internal_feedforward, torque, atol=1e-12)
                np.testing.assert_allclose(node.theta_id, theta + a.context.dt * rate, atol=1e-12)
                np.testing.assert_allclose(a.sample['internal_theta_rate'][i], rate, atol=1e-12)
                updated.append(np.linalg.norm(rate))
            self.assertEqual(np.linalg.norm(a.sample['internal_feedforward']) > 0., expected)
            self.assertEqual(max(updated) > 0., expected)
            self.assertGreater(np.linalg.norm(a.sample['internal_torque']), 0.)  # robust term, also at F_Id=0

    def test_wheel_and_arm_commands_are_not_limited_in_paper_simulation(self):
        sim = Simulator(load_config(ROOT / 'config' / 'parameter_estimation.yaml', viewer=False, plots=False))
        r = sim.algorithm.robots[0]
        cmd = np.r_[np.full(3, 8e3), np.full(7, 120.)]
        applied = r.apply_command(cmd, r.read_state(read_weld=False))
        ids = np.r_[r.arm_u, r.wheel_u]
        self.assertFalse(sim.model.actuator_ctrllimited[ids].any())
        self.assertFalse(sim.model.actuator_forcelimited[ids].any())
        self.assertFalse(sim.model.jnt_actfrclimited[sim.model.actuator_trnid[ids, 0]].any())
        self.assertFalse(applied.saturated.any())
        self.assertGreater(np.max(np.abs(applied.wheel_torque)), 200.)
        np.testing.assert_allclose(r.k.T @ applied.wheel_torque, cmd[:3])
        mujoco.mj_forward(sim.model, sim.data)
        np.testing.assert_allclose(sim.data.qfrc_actuator[r.wheel_v], applied.wheel_torque)
        np.testing.assert_allclose(sim.data.qfrc_actuator[r.arm_v], cmd[3:])

    def test_adaptation_and_actuators_do_not_use_load_diagnostics(self):
        cfg = load_config(ROOT / 'config' / 'parameter_estimation.yaml', viewer=False, plots=False, duration=.032)
        sim, other = Simulator(cfg), Simulator(cfg)
        alg, b = sim.algorithm, other.algorithm
        for robot in alg.robots:
            self.assertEqual(robot.k.shape, (4, 3))
            np.testing.assert_allclose(robot.k.T @ robot.force_to_motors, np.eye(3), atol=1e-12)
        initial = np.stack([n.theta_d.copy() for n in alg.nodes])
        read_board = b.payload.read_state

        def fake_board(*args, **kwargs):
            self.assertFalse(kwargs.get('with_acceleration', False))
            state = read_board(*args, **kwargs)
            return replace(state, p_com_W=state.p_com_W+3., position=state.position+2.)

        with (patch.object(b.payload, 'read_state', side_effect=fake_board),
              patch.object(type(b.robots[0]), '_read_weld_wrench', side_effect=[np.ones(6)*i
                           for i in range(2*len(alg.robots)*sim.steps)])):
            for k in range(sim.steps):
                previous = np.stack([n.theta_d.copy() for n in alg.nodes])
                alg.before_step(k)
                b.before_step(k)
                if k % alg.control_every == 0:
                    for i, node in enumerate(alg.nodes):
                        np.testing.assert_array_equal(alg.sample['dynamic_theta'][i], previous[i])
                        Yd = node.dynamic_regressor
                        self.assertEqual(Yd.shape, (10, 90))
                        expected = -node.gamma_d * (Yd.T @ node.sliding)
                        np.testing.assert_allclose(alg.sample['dynamic_theta_rate'][i], expected, atol=1e-12)
                        np.testing.assert_allclose(node.theta_d, previous[i] + alg.context.dt * expected, atol=1e-12)
                np.testing.assert_allclose(alg.sample['requested'], b.sample['requested'], atol=1e-12)
                np.testing.assert_allclose(alg.sample['dynamic_theta'], b.sample['dynamic_theta'], atol=1e-12)
                mujoco.mj_step(sim.model, sim.data)
                mujoco.mj_step(other.model, other.data)
                alg.after_step()
                b.after_step()
        final = alg.sample['dynamic_theta']
        self.assertGreater(np.max(np.abs(final[:, :10] - initial[:, :10])), 0.)   # chassis
        self.assertGreater(np.max(np.abs(final[:, 10:80] - initial[:, 10:80])), 0.)  # arm links
        shares = alg.context.shares
        self.assertTrue(np.all(np.linalg.norm(final[shares > 0., 80:] - initial[shares > 0., 80:], axis=1) > 0.))
        np.testing.assert_array_equal(final[shares == 0., 80:], initial[shares == 0., 80:])

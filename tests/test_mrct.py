"""Entry point, common simulator, and contact classification regression tests."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import main, parse_args
from src.analysis import tracking_residual_windows
from src.config import ROOT, load_config
from src.contact_audit import ContactAudit
from src.registry import algorithm_registry
from src.simulation import Simulator


SCHEMES = ('parameter_estimation', 'observer_admittance_pe')


def build(name, **options):
    return Simulator(load_config(ROOT / 'config' / f'{name}.yaml', **options))


class BoardResidualTests(unittest.TestCase):
    def test_moving_tail_and_fixed_reference_are_distinct(self):
        t = np.arange(38., step=.25)
        ref = np.zeros((len(t), 6))
        ref[:, 0] = np.minimum(t, 30.)
        pose = ref.copy()
        pose[:, 0] += np.where(t < 30., -.012, .001)
        pose[:, 5] += 2. * np.pi - .01
        log = dict(time=t, pose=pose, reference=ref)
        self.assertEqual(tracking_residual_windows(log, 30., 3.), {})
        self.assertEqual(set(tracking_residual_windows(log, 30., 30.)), {'transport_tail'})
        result = tracking_residual_windows(log, 30., 38. + 5.e-12)
        self.assertEqual(result['fixed_reference_tail']['samples'], 8)
        self.assertEqual(result['fixed_reference_last_5s']['samples'], 20)
        np.testing.assert_allclose(result['fixed_reference_last_5s']['xyz_slope_mm_s'], 0., atol=1.e-12)
        np.testing.assert_allclose(result['transport_tail']['xyz_signed_mean_mm'], [-12., 0., 0.])
        self.assertAlmostEqual(result['fixed_reference_tail']['position_mean_norm_mm'], 1.)
        self.assertAlmostEqual(result['fixed_reference_tail']['rpy_mean_abs_deg'][2], np.rad2deg(.01))
        ref[t > 30., 1] = t[t > 30.]
        self.assertNotIn('fixed_reference_tail', tracking_residual_windows(log, 30., 38.))


class PaperEntryTests(unittest.TestCase):
    def test_cli_overrides_are_opt_in(self):
        defaults = parse_args([])
        self.assertEqual(defaults.config, ROOT / 'config' / 'parameter_estimation.yaml')
        self.assertIsNone(defaults.viewer)
        self.assertIsNone(defaults.plots)
        for flag in ('viewer', 'plots'):
            self.assertIs(getattr(parse_args([f'--{flag}']), flag), True)
            self.assertIs(getattr(parse_args([f'--no-{flag}']), flag), False)

    def test_recording_hook_observes_initial_and_completed_steps(self):
        with tempfile.TemporaryDirectory() as output:
            for name in SCHEMES:
                with self.subTest(name=name):
                    options = dict(duration=.004, viewer=False, plots=False, output=output)
                    plain, _ = build(name, **options).run()
                    sim = build(name, **options)
                    frames = []
                    recorded, status = sim.run(on_state=lambda d: frames.append((d.time, d.qpos.copy())))
                    self.assertEqual(status, 'completed')
                    np.testing.assert_allclose([t for t, _ in frames], np.arange(sim.steps + 1) * sim.dt)
                    np.testing.assert_array_equal(frames[-1][1], sim.data.qpos)
                    for file in ('transport.npz', 'internal_wrench_full_rate.npz'):
                        with np.load(plain / file) as a, np.load(recorded / file) as b:
                            self.assertEqual(set(a.files), set(b.files))
                            for key in a.files:
                                np.testing.assert_array_equal(a[key], b[key], err_msg=key)

    def test_stop_peak_uses_post_command_full_rate_loads_and_correct_window(self):
        with tempfile.TemporaryDirectory() as output:
            for name in SCHEMES:
                cfg = load_config(ROOT/'config'/'parking'/f'{name}.yaml', viewer=False, plots=False,
                                  duration=.08, output=output)
                cfg['trajectory'].update(duration=.04, brake_lead_s=.01)
                sim = Simulator(cfg)
                path, status = sim.run()
                self.assertEqual(status, 'completed')
                summary = json.loads((path/'summary.json').read_text('utf-8'))
                self.assertAlmostEqual(summary['board_pose_residual']['transport_tail']['window_s'][1], .05)
                audit = summary['braking_and_hold']
                with np.load(path/'internal_wrench_full_rate.npz') as raw:
                    mask = raw['time'] >= .03 - 1.e-9
                    norm = np.linalg.norm(raw['internal_wrench'][mask, :, :3], axis=-1)
                    step, arm = np.unravel_index(norm.argmax(), norm.shape)
                    self.assertEqual(audit['force_peak_robot'], arm + 1)
                    self.assertEqual(audit['force_peak_time_s'], raw['time'][mask][step])
                    self.assertEqual(audit['peak_single_arm_force_N'], norm[step, arm])

    def test_check_config_does_not_write_results(self):
        with tempfile.TemporaryDirectory() as output:
            for name in SCHEMES:
                with self.subTest(name=name):
                    config = ROOT / 'config' / f'{name}.yaml'
                    self.assertEqual(main(['--config', str(config), '--check-config', '--output', output]), 0)
                    self.assertEqual(list(Path(output).iterdir()), [])

    def test_registry_includes_only_two_schemes(self):
        self.assertEqual(set(algorithm_registry.available), {name.lower() for name in SCHEMES})
        for bad in ('fully2', 'wyn2', 'wyn3', 'impedance_control', 'observer_only_pe'):
            with self.assertRaisesRegex(ValueError, 'unknown'):
                algorithm_registry.resolve(bad)

    def test_both_papers_use_collision_enabled_grasp_keyframe(self):
        for name in SCHEMES:
            with self.subTest(name=name):
                sim = build(name, duration=.01)
                m, d = sim.model, sim.data
                scene = ET.parse(sim.settings['model'])
                expected = {(f'robot{i}/panda_{part}', 'grasped_object') for i in range(1, 5)
                            for part in ('link8', 'hand', 'leftfinger', 'rightfinger')}
                self.assertEqual({(e.attrib['body2'], e.attrib['body1']) for e in scene.findall('.//exclude')}, expected)
                ref = mujoco.MjModel.from_xml_path(sim.settings['model'])
                self.assertEqual(m.nexclude, ref.nexclude)
                self.assertFalse(m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_CONTACT))
                for key in ('geom_contype', 'geom_conaffinity', 'exclude_signature'):
                    np.testing.assert_array_equal(getattr(m, key), getattr(ref, key))
                np.testing.assert_allclose(d.site_xpos[[m.site(f'grasp_r{i}').id for i in range(1, 5)]],
                                           d.site_xpos[[m.site(f'robot{i}/end_effector_frame').id for i in range(1, 5)]],
                                           atol=2e-5)
                self.assertFalse(ContactAudit(m).observe(d, 0., initial=True))

    def test_contact_categories_and_first_time(self):
        sim = build(SCHEMES[0], duration=.01)
        m = sim.model
        audit = ContactAudit(m)
        geom = lambda name: int(m.body_geomadr[m.body(name).id])
        link2, link4 = [geom(f'robot1/panda_link{i}') for i in (2, 4)]
        other, board = geom('robot2/panda_link4'), m.geom('glass_collision').id
        roller, ground = geom('robot1/front_left_roller_0_link'), m.geom('ground').id
        make = lambda a,b: SimpleNamespace(geom=(a,b), efc_address=0, dist=-.01)
        d = SimpleNamespace(contact=[make(link2, link4), make(link4, link2), make(link2, other),
                                     make(board, link2), make(link2, ground), make(ground, roller)])
        audit.observe(d, .123)
        audit.observe(d, .456)
        metrics = audit.summary()
        self.assertEqual(metrics['other']['steps'], 0)
        for key in ('self_collision', 'robot_robot', 'payload_bypass', 'unexpected_ground'):
            self.assertEqual(metrics[key]['steps'], 2)
            self.assertEqual(metrics[key]['first_step']['time_s'], .123)
            self.assertEqual(len(metrics[key]['first_step']['pairs']), 1)

    def test_planar_base_and_nullspace_collision_task(self):
        for name in SCHEMES:
            with self.subTest(name=name):
                sim = build(name, duration=.01)
                m, alg = sim.model, sim.algorithm
                for i in range(1, 5):
                    joints = [m.joint(f'robot{i}/{joint}') for joint in ('base_x', 'base_y', 'base_yaw')]
                    self.assertEqual([int(m.jnt_type[j.id]) for j in joints], [
                        int(mujoco.mjtJoint.mjJNT_SLIDE), int(mujoco.mjtJoint.mjJNT_SLIDE),
                        int(mujoco.mjtJoint.mjJNT_HINGE)])
                    self.assertEqual(alg.clearance.columns[i - 1].shape, (10,))
                payload = m.body('grasped_object').id
                self.assertEqual(m.jnt_type[m.body_jntadr[payload]], mujoco.mjtJoint.mjJNT_FREE)
                original_margin = m.geom_margin.copy()
                alg.before_step(0)
                np.testing.assert_array_equal(m.geom_margin, original_margin)
                self.assertGreater(sim.data.ncon, 0)  # planar-base wheel preload contacts
                self.assertFalse(ContactAudit(m).observe(sim.data, 0., initial=True))
                # Select the most urgent controllable pair using its normalized
                # pair-specific safety margin (the largest activation).
                safe = sim.cfg['collision_avoidance']['pair_safe_m']
                bands = sim.cfg['collision_avoidance']['pair_activation_m']
                for i, (ga, gb) in enumerate(alg.clearance.active_pair, 1):
                    link7 = f'robot{i}/panda_link7'
                    candidates = [((0.02033545-safe['self_arm'])/bands['self_arm'],
                                   0.02033545-safe['self_arm'], {f'robot{i}/panda_link5', link7}),
                                  ((0.06316267-safe['payload'])/bands['payload'],
                                   0.06316267-safe['payload'], {'grasped_object', link7})]
                    _, margin, bodies = min(candidates, key=lambda item: item[0])
                    self.assertEqual({m.body(int(m.geom_bodyid[g])).name for g in (ga, gb)}, bodies)
                    self.assertAlmostEqual(alg.clearance.margin[i-1], margin, delta=2e-6)
                self.assertTrue(np.all(alg.clearance.active_pair[:, 0] >= 0))
                np.testing.assert_allclose(
                    alg.clearance.activation,
                    np.clip(1. - alg.clearance.margin /
                            np.array([alg.clearance.activation_band[tuple(pair)]
                                      for pair in alg.clearance.active_pair]), 0., 1.), atol=1e-12)
                self.assertFalse(np.any(alg.clearance.margin_is_lower_bound))
                self.assertGreaterEqual(np.linalg.norm(alg.clearance.xi), 0.)
                coordinate_maps = np.tile(np.eye(10), (4, 1, 1))
                from src.algorithms.parameter_estimation.tools.geometry import rz
                for i, state in enumerate([r.read_state(read_weld=False) for r in alg.robots]):
                    coordinate_maps[i, :2, :2] = rz(state.heading)[:2, :2]
                analytic = float(alg.clearance.gradient[0, 8])
                qpos_idx = m.jnt_qposadr[m.joint('robot1/panda_joint6').id]
                q0 = sim.data.qpos[qpos_idx]
                h = 1e-5
                sim.data.qpos[qpos_idx] = q0 + h
                mujoco.mj_forward(m, sim.data)
                alg.clearance.evaluate(sim.data, coordinate_maps)
                margin_plus = alg.clearance.margin[0]
                sim.data.qpos[qpos_idx] = q0 - h
                mujoco.mj_forward(m, sim.data)
                alg.clearance.evaluate(sim.data, coordinate_maps)
                margin_minus = alg.clearance.margin[0]
                sim.data.qpos[qpos_idx] = q0
                mujoco.mj_forward(m, sim.data)
                alg.clearance.evaluate(sim.data, coordinate_maps)
                np.testing.assert_allclose(analytic, (margin_plus - margin_minus) / (2 * h),
                                           atol=3e-5)
                np.testing.assert_allclose(alg.nodes[0].ca_priority_jacobian @
                                           alg.nodes[0].ca_nullspace_projector, 0., atol=1e-12)

    def test_weld_load_on_rotated_free_payload_matches_wrist_measurement(self):
        from weld_oracle import shift_wrenches, weld_wrenches
        sim = build('parameter_estimation')
        m, d = sim.model, sim.data
        body = m.body('grasped_object').id
        adr = m.jnt_qposadr[m.body_jntadr[body]]
        mujoco.mju_axisAngle2Quat(d.qpos[adr+3:adr+7], np.array([1., 0., 0.]), .05)
        mujoco.mj_forward(m, d)
        for robot in sim.algorithm.robots:
            rows = np.flatnonzero((d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
                                  & (d.efc_id == robot.weld_id))
            adapter = SimpleNamespace(_model=m, grasp_weld=robot.weld_id, ee=robot.site)
            _, on_board = weld_wrenches(d, adapter, rows)
            np.testing.assert_allclose(robot._read_weld_wrench(),
                shift_wrenches(on_board, d.site_xpos[robot.grasp], d.site_xpos[robot.site]), atol=1e-10)

    def test_self_collision_clearance_gradient_matches_finite_difference(self):
        from src.collision_avoidance import ClearanceTask

        dummies = ''.join(
            f'<body name="robot1/d{i}"><joint type="slide" axis="0 1 0"/>'
            '<geom type="sphere" size=".01" contype="0" conaffinity="0"/></body>'
            for i in range(5))
        xml = f"""<mujoco><worldbody>
        <geom name="ground" type="plane" size="2 2 .1" pos="0 0 -5"/>
        <body name="robot1/base_footprint">
        <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint axis="0 0 1"/>
        <geom size=".01" contype="0" conaffinity="0" mass=".1"/>
        <body name="robot1/panda_leftfinger"><geom size=".01" contype="0" conaffinity="0" mass=".1"/></body>
        <body name="robot1/panda_rightfinger"><geom size=".01" contype="0" conaffinity="0" mass=".1"/></body>
        <body name="robot1/a" pos="-.2 0 0"><joint type="slide" axis="1 0 0"/>
        <geom type="sphere" size=".1"/></body>
        <body name="robot1/b" pos=".2 0 0"><joint type="slide" axis="1 0 0"/>
        <geom type="sphere" size=".1"/></body>{dummies}</body></worldbody></mujoco>"""
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        ca_cfg = load_config(ROOT / 'config' / 'parameter_estimation.yaml')['collision_avoidance']
        ca_cfg['pair_safe_m'] = {'self_arm': .1, 'base_arm': .1, 'payload': .1, 'robot_robot': .1}
        ca_cfg['pair_activation_m'] = {'self_arm': .2, 'base_arm': .2,
                                       'payload': .2, 'robot_robot': .2}
        ca = ClearanceTask(m, [SimpleNamespace(columns=np.arange(10))], ca_cfg)
        maps = np.eye(10)[None]
        mujoco.mj_forward(m, d)
        ca.evaluate(d, maps)
        self.assertAlmostEqual(ca.margin[0], .1, places=12)
        expected = np.zeros(10); expected[3:5] = [-1., 1.]
        np.testing.assert_allclose(ca.gradient[0], expected, atol=1e-12)
        analytic = ca.gradient[0].copy()
        h = 1e-6
        for dof in (3, 4):
            qadr = m.jnt_qposadr[dof]
            values = []
            for delta in (h, -h):
                d.qpos[:] = 0.
                d.qpos[qadr] = delta
                mujoco.mj_forward(m, d)
                ca.evaluate(d, maps)
                values.append(ca.margin[0])
            self.assertAlmostEqual((values[0]-values[1])/(2*h), analytic[dof], delta=1e-8)

    def test_external_clearance_and_filter_rhs(self):
        from src.collision_avoidance import ClearanceTask
        # A spherical obstacle fixed to the world, and a spherical planar base.
        links = ''.join('<body><joint/><geom size=".01" mass="1" contype="0" conaffinity="0"/>'
                        for _ in range(7)) + '</body>' * 7
        xml = f"""<mujoco><worldbody><geom name="ground" type="plane" size="1 1 .1" pos="0 0 -3"/>
        <geom size=".1" pos="-.25 0 0"/><body name="robot1/base_footprint">
        <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint axis="0 0 1"/>
        <geom size=".1"/><body name="robot1/panda_leftfinger"/><body name="robot1/panda_rightfinger"/>
        {links}</body></worldbody></mujoco>"""
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        ca = ClearanceTask(m, [SimpleNamespace(columns=np.arange(10))],
                           load_config(ROOT / 'config' / 'parameter_estimation.yaml')['collision_avoidance'])
        T = np.eye(10)[None]
        T[0, :2, :2] = [[0., -1.], [1., 0.]]  # body frame yaw = 90 degrees
        mujoco.mj_forward(m, d)
        ref = ca.evaluate(d, T)
        np.testing.assert_allclose(ca.margin, [.05 - ca.safe_m], atol=1e-14)
        np.testing.assert_allclose(ca.gradient[0], -np.eye(10)[1], atol=1e-14)
        np.testing.assert_allclose(ref, ca.gain * ca.activation[:, None] * ca.gradient)
        vel, acc = ca.step(d, .001, T)
        np.testing.assert_array_equal(vel, 0.)
        expected = np.sign(ref) * (ca.k1 * abs(ref)**ca.alpha + ca.k2 * abs(ref)**ca.beta)
        np.testing.assert_allclose(acc, expected)
        np.testing.assert_allclose(ca.xi, .001 * expected)
        d.qpos[0] = 1.
        mujoco.mj_forward(m, d)
        np.testing.assert_array_equal(ca.evaluate(d, T), 0.)
        self.assertTrue(ca.margin_is_lower_bound[0])
        d.qpos[0] = -.1
        mujoco.mj_forward(m, d)
        recovered = ca.evaluate(d, T)
        self.assertLess(ca.margin[0], -ca.safe_m)
        self.assertFalse(ca.margin_is_lower_bound[0])
        # World +x separation is body -y in this 90-degree basis.
        np.testing.assert_allclose(ca.gradient[0], -np.eye(10)[1], atol=1e-14)
        self.assertGreater((T[0] @ recovered[0])[0], 0.)

        # The null-space row derivative includes the activation ramp on a
        # smooth, unchanged witness pair.
        d.qpos[0] = 0.
        ca.evaluate(d, T)
        h0 = ca.activation[:, None] * ca.gradient
        d.qpos[1] = .01
        _, _ = ca.step(d, .01, T)
        h1 = ca.activation[:, None] * ca.gradient
        np.testing.assert_allclose(ca.activation_gradient_rate, (h1-h0)/.01, atol=1e-12)

    def test_ca_velocity_and_acceleration_preserve_higher_tasks(self):
        rng = np.random.default_rng(42)
        vel, acc = rng.normal(size=(2, 10))
        for name in SCHEMES:
            with self.subTest(name=name):
                sim = build(name)
                a = sim.algorithm
                robot = a.robots[0]
                sim.data.time = .1
                sim.data.qvel[robot.columns] = rng.normal(size=10)
                mujoco.mj_forward(sim.model, sim.data)
                node = a.nodes[0]
                state = robot.read_state(read_weld=False)
                obs = node.observe(state)
                args = (state, node.xo, np.zeros(6), np.zeros(6), obs,
                        np.zeros(6), np.zeros(6), sim.dt)
                v0, a0 = node.motion(*args)
                v1, a1 = node.motion(*args, vel, acc)
                J = node.ca_priority_jacobian
                dJ = obs.jacobian_rate
                self.assertGreater(np.linalg.norm(v1-v0), 1e-4)
                np.testing.assert_allclose(J @ (v1-v0), 0., atol=1e-11)
                np.testing.assert_allclose(J @ (a1-a0) + dJ @ (v1-v0), 0., atol=1e-10)

    def test_archive_contains_full_rate_contacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in SCHEMES:
                sim = build(name, duration=.02, viewer=False, plots=False, output=tmp)
                directory, status = sim.run()
                self.assertEqual(status, 'completed')
                summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
                with np.load(directory / 'transport.npz') as log:
                    self.assertIn('ca_margin_m', log.files)
                    self.assertIn('ca_margin_is_lower_bound', log.files)
                self.assertEqual(summary['physics_steps'], sim.steps)
                self.assertEqual(summary['contacts']['self_collision']['steps'], 0)
                self.assertTrue(summary['collision_free_run'])
                self.assertIn('ca_minimum_margin_lower_bound_m', summary)



"""Cross-controller regression tests for the common reference and display units."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ROOT, load_config
from src.simulation import Simulator
from src.trajectories.shared_transport import shared_transport


class SharedTransportTests(unittest.TestCase):
    def test_reference_height_does_not_rescale_with_keyframe(self):
        settings = load_config(ROOT/'config'/'observer_admittance_pe.yaml')['trajectory']
        for z in (.65, .975):
            trajectory = shared_transport([0., 0., z, 0., 0., 0.], settings)
            self.assertAlmostEqual(trajectory.home[2], .975)
            for t in (0., 15., 30.):
                self.assertAlmostEqual(trajectory.sample(t).x_W[2], .975)

    def test_controller_reference_and_derivatives(self):
        cfgs = [load_config(ROOT/'config'/f'{name}.yaml', viewer=False, plots=False)
                for name in ('parameter_estimation', 'observer_admittance_pe')]
        self.assertEqual(cfgs[0]['trajectory'], cfgs[1]['trajectory'])
        a, b = [Simulator(cfg).algorithm for cfg in cfgs]
        self.assertEqual(cfgs[0]['trajectory']['kind'], 'paper')
        for t in (0., 2., 5., 30.):
            expected = np.array([.1*np.sin(t) + .2*t, np.cos(.3*t) - 1.,
                                 .975, 0., 0., .2*(np.cos(t) - 1.)])
            np.testing.assert_allclose(a.trajectory.sample(t).x_W, expected, atol=1e-12)
        np.testing.assert_allclose(a.trajectory.sample(0.).dx_W, [.3, 0., 0., 0., 0., 0.])
        self.assertAlmostEqual(a.trajectory.yaw_amplitude, .2)
        for t in (.23, 11., 30.):
            ref = a.trajectory.sample(t)
            self.assertAlmostEqual(ref.x_W[5], .2*(np.cos(t)-1.))
            self.assertAlmostEqual(ref.dx_W[5], -.2*np.sin(t))
            self.assertAlmostEqual(ref.ddx_W[5], -.2*np.cos(t))
        # Harmonic allocation functions span the restored reference exactly.
        coefficients = np.zeros((4, 6))
        coefficients[0, 0], coefficients[1, 0] = .1, .2
        coefficients[2, 1], coefficients[3, 5] = 1., .2
        for t in (.23, 11., 30.):
            basis = a.trajectory.basis(t)
            position, velocity, acceleration = a.trajectory.sample_arrays(t)
            np.testing.assert_allclose(a.trajectory.home + basis[0] @ coefficients, position, atol=1e-12)
            np.testing.assert_allclose(basis[1] @ coefficients, velocity, atol=1e-12)
            np.testing.assert_allclose(basis[2] @ coefficients, acceleration, atol=1e-12)
        for t in (0., .23, 1.02, 2., 4.999, 11., 30.):
            ref = a.trajectory.sample(t)
            other = b.trajectory.sample(t)
            for field in ('x_W', 'dx_W', 'ddx_W'):
                np.testing.assert_array_equal(getattr(ref, field), getattr(other, field))
        for t in (.23, 1.02, 11.):
            h = 1e-5
            ref = a.trajectory.sample(t)
            prior, after = a.trajectory.sample(t-h), a.trajectory.sample(t+h)
            np.testing.assert_allclose((after.x_W-prior.x_W)/(2*h), ref.dx_W, atol=1e-8)
            np.testing.assert_allclose((after.dx_W-prior.dx_W)/(2*h), ref.ddx_W, atol=1e-8)
        self.assertEqual(a.default_duration, b.default_duration)

    def test_parking_clock_and_allocation_basis(self):
        original = load_config(ROOT/'config/parameter_estimation.yaml')
        parking = [load_config(ROOT/'config/parking'/f'{name}.yaml')
                   for name in ('parameter_estimation', 'observer_admittance_pe')]
        self.assertEqual(parking[0]['trajectory'], parking[1]['trajectory'])
        for cfg in parking:
            self.assertEqual(cfg['simulation']['duration'], 52.)
        home = np.array([-.3, .5, .65, 0., 0., .3])
        curve, stop = (shared_transport(home, cfg['trajectory']) for cfg in (original, parking[0]))
        self.assertEqual(stop.end_time, 32.)
        coeff = np.zeros((4, 6))
        coeff[0, 0], coeff[1, 0], coeff[2, 1], coeff[3, 5] = .1, .2, 1., .2
        for t in (0., 10.5, 28.):
            np.testing.assert_array_equal(stop.sample_arrays(t), curve.sample_arrays(t))
            np.testing.assert_array_equal(stop.basis(t), curve.basis(t))
        np.testing.assert_array_equal(stop.sample(32.).x_W, curve.sample(30.).x_W)
        for t in (32., 32.01, 52.):
            np.testing.assert_array_equal(stop.sample_arrays(t)[1:], np.zeros((2,6)))
            np.testing.assert_array_equal(stop.basis(t)[1:], np.zeros((2,4)))
        last = 28.
        for t in np.linspace(28., 32., 17):
            f, df, ddf = stop.basis(t)
            self.assertGreaterEqual(f[1], last)
            last = f[1]
            x, v, a = stop.sample_arrays(t)
            np.testing.assert_allclose(np.stack([stop.home+f@coeff, df@coeff, ddf@coeff]), [x,v,a], atol=1.e-12)
            h = 1.e-5
            left, right = stop.sample_arrays(t-h), stop.sample_arrays(t+h)
            for k, expected in enumerate((v,a)):
                np.testing.assert_allclose((right[k]-left[k])/(2*h), expected, atol=1.e-6)
        for value in (-1., 30., float('nan')):
            with self.assertRaises(ValueError):
                shared_transport(home, dict(original['trajectory'], brake_lead_s=value))

    def test_both_modes_generate_six_component_plots(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('parameter_estimation', 'observer_admittance_pe'):
                with self.subTest(name=name):
                    cfg = load_config(ROOT/'config'/f'{name}.yaml', viewer=False, plots=True,
                                      duration=.025, output=tmp)
                    path, status = Simulator(cfg).run()
                    self.assertEqual(status, 'completed')
                    for filename in ('trajectory_error_6d.png', 'internal_wrench_6d.png', 'scene_snapshots.png', 'ca_safety_margin.png',
                                     'solved_internal_wrench_sum_6d.png'):
                        self.assertTrue((path/filename).is_file())
                    with np.load(path/'internal_wrench_full_rate.npz') as history, np.load(path/'transport.npz') as log:
                        parts = [log['wrist_rate_'+key] for key in ('sliding','allocation','observer')]
                        self.assertEqual(parts[0].shape, (len(log['time']),4,6))
                        np.testing.assert_allclose(sum(parts), log['wrist_rate_residual'], atol=1.e-11)
                        times = history['time']
                        wi = history['internal_wrench']
                        dt = times[1] - times[0]
                        self.assertEqual(wi.shape, (round(.025/dt), 4, 6))
                        np.testing.assert_allclose(np.diff(times), dt, atol=1e-12)
                        W = history['wrench_at_com']
                        np.testing.assert_allclose(wi, W - .25 * W.sum(axis=1, keepdims=True), atol=1e-10)
                        np.testing.assert_allclose(wi.sum(axis=1), 0., atol=1e-10)
                        np.testing.assert_array_equal(wi[np.rint(log['force_time']/dt).astype(int)], log['internal_wrench'])
                        self.assertFalse((path/'internal_force_norm.png').exists())
                        self.assertEqual(log['internal_wrench'].shape[1:], (4, 6))
                        if name == 'observer_admittance_pe':
                            self.assertTrue((path/'energy_tank.png').is_file())
                            for key in ('stiffness', 'energy', 'internal_used', 'force_time_used'):
                                self.assertIn(key, history)
                            np.testing.assert_array_equal(history['internal_used'][1:], wi[:-1])
                            np.testing.assert_array_equal(history['force_time_used'][1:], times[:-1])
                        self.assertTrue((path/'subtask_min_singular_value.png').is_file())
                        self.assertTrue(np.isfinite(log['subtask_min_singular_value']).all())
                        np.testing.assert_allclose(log['internal_wrench'].sum(axis=1), 0., atol=1e-10)

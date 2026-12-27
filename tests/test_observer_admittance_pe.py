"""The hybrid swaps the source of references, not the PE plant, force sign or torque law."""
from pathlib import Path
import sys
import unittest
import mujoco
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import ROOT,load_config
from src.simulation import Simulator
from src.kinematics import rpy_matrix
from src.trajectories.shared_transport import PoseReference
from src.algorithms.observer_admittance_pe import grasp_aux
from src.algorithms.parameter_estimation.controllers.paper import PaperNode
from src.algorithms.parameter_estimation.scenario import ParameterEstimationScenario
from src.algorithms.observer_admittance.observer import DistributedDesiredObserver
from src.algorithms.observer_admittance.admittance import PaperAdmittanceController


def build(name):return Simulator(load_config(ROOT/'config'/f'{name}.yaml',viewer=False,plots=False))


class HybridTests(unittest.TestCase):
    def test_contract_and_donor_parameters(self):
        pe,hy=[load_config(ROOT/'config'/f'{n}.yaml') for n in ('parameter_estimation','observer_admittance_pe')]
        for k in ('communication','plant','collision_avoidance','actuation','simulation','trajectory'):
            self.assertEqual(hy[k],pe[k],k)
        p, h = (cfg['parameter_estimation'] for cfg in (pe, hy))
        # Equal laws and uncertain priors; branch-specific feedback tuning is allowed.
        feedback = {'kv', 'ks', 'tracking_gain', 'cross_coupling_gain', 'krc', 'mu'}
        self.assertEqual({k:v for k,v in p.items() if k not in feedback},
                         {k:v for k,v in h.items() if k not in feedback})
        self.assertEqual(h['kv'][3:], p['kv'][3:])
        self.assertEqual(h['kv'][:3], [3200,3200,650])
        self.assertEqual(h['tracking_gain'], [38,38,20,18,18,28])
        self.assertEqual(hy['admittance']['mass'], [12.8]*3 + [36]*3)
        self.assertEqual(hy['admittance']['stiffness_initial'], [880,880,1080,1600,1600,1600])
        sim=build('observer_admittance_pe');alg=sim.algorithm
        self.assertEqual(alg.before_step.__func__,ParameterEstimationScenario.before_step)
        self.assertFalse(hasattr(alg,'allocator'));self.assertTrue(all(type(n) is PaperNode for n in alg.nodes))
        self.assertTrue(all(type(o) is DistributedDesiredObserver for o in alg.desired_observers))
        self.assertEqual(len(alg.filters),4)
        self.assertTrue(all(type(a) is PaperAdmittanceController for a in alg.filters))
        self.assertEqual(alg.neighbors[1],(0,2));self.assertEqual(alg.observer_edges[1],(0,))
        alg.before_step(0);np.testing.assert_allclose(alg.sample['desired_observer_error'][0],0.)
        np.testing.assert_array_equal(alg.sample['desired_observer_error'][1],-np.stack(alg.trajectory.sample_arrays(0.)))
        self.assertEqual(alg.nodes[0].dynamic_regressor.shape,(10,90))
        self.assertNotIn('trajectory_theta',alg.sample)

    def test_reference_lever_derivatives(self):
        r=np.array([.5,-.3,.2]);x=np.linspace(-.2,.3,6);v=np.linspace(-.1,.5,6);a=np.linspace(.3,-.1,6)
        def p(t):
            y=x+t*v+.5*t*t*a
            return y[:3]+rpy_matrix(y[3:])@r
        h=1.e-4;g=grasp_aux(PoseReference(x,v,a),r)
        np.testing.assert_allclose(g.x_W[:3],p(0));np.testing.assert_allclose(g.dx_W[:3],(p(h)-p(-h))/(2*h),atol=1e-8)
        np.testing.assert_allclose(g.ddx_W[:3],(p(h)+p(-h)-2*p(0))/h**2,atol=1e-7)

    def test_port_delay_and_no_wrist_feedback_to_base_target(self):
        sim=build('observer_admittance_pe');alg=sim.algorithm
        # Perturb only the wrist filter. The base reference must not follow it.
        other=build('observer_admittance_pe').algorithm
        other.filters[0].x_ic_W[0] += .2
        alg.before_step(0);other.before_step(0)
        np.testing.assert_array_equal(alg.sample['nominal_grasp_aux'],other.sample['nominal_grasp_aux'])
        np.testing.assert_array_equal(alg.sample['subtask_error'],other.sample['subtask_error'])
        self.assertGreater(np.abs(alg.sample['desired_ee']-other.sample['desired_ee']).max(),.1)
        prev=alg.last_internal.copy()
        for k in range(8):
            if k:alg.before_step(k)
            np.testing.assert_array_equal(alg.sample['admittance_input'],prev)
            self.assertAlmostEqual(alg.sample['force_time_used'],max(0,k-1)*sim.dt)
            mujoco.mj_step(sim.model,sim.data);solved=alg.after_step(); w=solved['wrench_at_com']
            np.testing.assert_allclose(solved['internal_wrench'],w-w.mean(axis=0),atol=1e-10)
            prev=solved['internal_wrench'].copy()
        self.assertGreater(np.linalg.norm(prev),.01)


    def test_hybrid_energy_tank_state_is_live_and_recorded(self):
        alg = build('observer_admittance_pe').algorithm
        alg.before_step(0)
        self.assertIn('energy', alg.sample)
        np.testing.assert_array_equal(alg.sample['energy'], np.full(4, 10.0))
        self.assertTrue(all(type(node) is PaperAdmittanceController for node in alg.filters))

        # The hybrid logs the same tank states owned by the four active admittance
        # controllers; it does not create a detached diagnostic-only tank.
        sentinels = np.array([2.0, 3.0, 4.0, 5.0])
        for node, value in zip(alg.filters, sentinels, strict=True):
            node.h_i = value
        alg.before_step(1)
        np.testing.assert_array_equal(alg.sample['energy'], sentinels)


    def test_tank_uses_paper_switches_and_no_discrete_clipping(self):
        cfg = load_config(ROOT / 'config' / 'observer_admittance_pe.yaml')
        x, dx = np.zeros(6), np.zeros(6)
        # Use a known adaptation rate: this test is independent of transport tuning.
        params = dict(cfg['admittance'], gamma_force=[2.] * 6)
        adm = PaperAdmittanceController(x, dx, params)
        ref = PoseReference(np.ones(6), dx, dx)
        dt = .001
        adm.h_i = adm.h_min
        previous = adm.K_3_i.copy()
        adm.step(ref, x, dx, np.ones(6) * 1e5, dt)
        np.testing.assert_array_equal(adm.K_3_i, previous)  # Eq. (41)
        self.assertEqual(adm.h_i, adm.h_min)
        adm.h_i += .0001
        adm.step(ref, x, dx, np.ones(6) * 1e5, dt)
        np.testing.assert_allclose(adm.K_3_i - previous, 2 * adm.s_i * dt)  # Eq. (39)/(40)
        self.assertAlmostEqual(adm.h_i, adm.h_min + .0001 - adm.s_i.sum() * dt)
        adm.h_i = adm.h_max
        adm.step(ref, x, np.ones(6), np.zeros(6), dt)
        self.assertEqual(adm.h_i, adm.h_max)  # Eq. (43)
        # Rate projection acts at the bound, not preemptively within one Euler step.
        adm.h_i = .5 * (adm.h_min + adm.h_max)
        adm.K_3_i[:] = adm.K_upper - .001
        adm.step(ref, x, dx, np.ones(6) * 1e5, dt)
        np.testing.assert_allclose(adm.K_3_i, adm.K_upper - .001 + 2 * adm.s_i * dt)
        previous = adm.K_3_i.copy()
        adm.step(ref, x, dx, np.ones(6) * 1e5, dt)
        np.testing.assert_array_equal(adm.K_3_i, previous)

        # At the lower bound a negative product still increases stiffness.
        adm.K_3_i[:] = adm.K_lower
        adm.step(ref, x, dx, -np.ones(6), dt)
        np.testing.assert_allclose(adm.K_3_i, adm.K_lower + 2. * dt)

    def test_eq39_negative_product_and_eq42_power(self):
        params = load_config(ROOT / 'config' / 'observer_admittance_pe.yaml')['admittance']
        params.update(stiffness_initial=[300.]*6, gamma_force=[2.]*6, energy_initial=2.)
        zero = np.zeros(6)
        ref = PoseReference(np.array([.01, 0., 0., 0., 0., 0.]), zero, zero)
        for sign in (-1., 1.):
            node = PaperAdmittanceController(zero, zero, params)
            force = np.array([sign*10., 0., 0., 0., 0., 0.])
            corrected = node.step(ref, zero, zero, force, .00025)
            self.assertAlmostEqual(node.K_3_i[0], 300.00005, places=11)
            self.assertAlmostEqual(node.dh_i, -1.e-5, places=13)
            self.assertAlmostEqual(node.h_i, 2. - .00025e-5, places=13)
            # Eq. (49) retains the SIGN of the same measurement.
            M = node.M_3_i
            expected = (-M * corrected.ddx_W - 2. * np.sqrt(300.*M) * corrected.dx_W
                        + 300. * (ref.x_W - corrected.x_W))
            np.testing.assert_allclose(expected, force, atol=1e-12)

if __name__=='__main__':unittest.main()

"""Hybrid reference layer only. The PE plant, sensors, allocation and torque stay native."""
import numpy as np

from ..kinematics import rpy_chart, rpy_matrix
from ..registry import algorithm_registry
from ..trajectories.shared_transport import PoseReference
from .observer_admittance.admittance import PaperAdmittanceController
from .observer_admittance.observer import DistributedDesiredObserver
from .parameter_estimation.observers.paper import rotated_offset
from .parameter_estimation.scenario import ParameterEstimationScenario


def stack(refs):
    return tuple(np.stack([getattr(r, key) for r in refs]) for key in ('x_W', 'dx_W', 'ddx_W'))


def grasp_aux(board, lever):
    x, v, a = board.x_W.copy(), board.dx_W.copy(), board.ddx_W.copy()
    arm, vel, acc = rotated_offset(x[3:], v[3:], a[3:], lever)
    x[:3] += arm; v[:3] += vel; a[:3] += acc
    return PoseReference(x, v, a)


@algorithm_registry.register('observer_admittance_pe')
class ObserverAdmittancePE(ParameterEstimationScenario):
    def initialize_reference(self, cfg):
        ctx = self.context
        comm = cfg['reference_observer']
        self.pins = tuple(comm['pinned'])
        self.observer_edges = [tuple(j-1 for j in js) for js in comm['neighbors']]
        n = len(self.robots)
        if (len(self.pins) != n or not any(self.pins) or len(self.observer_edges) != n
                or any(j not in range(n) for js in self.observer_edges for j in js)):
            raise ValueError('Invalid desired observer communication graph')
        initial = self.trajectory.sample(0.)
        self.desired_observers = [DistributedDesiredObserver(initial if pin else np.zeros(6), cfg['desired_observer'])
                                  for pin in self.pins]
        self.filters = []
        self.aux_eta = [None]*n
        for i, r in enumerate(self.robots):
            x, v = self.wrist_state(r.read_state(read_weld=False), i)
            self.filters.append(PaperAdmittanceController(x, v, cfg['admittance']))
        # As in IC, t=0 uses the solved grasp load under the initial controls.
        self.last_internal = self.grasp_loads()[-1]
        self.last_solve_time = 0.
        # PE base_bias is a physical grasp calibration, not a follower's observer startup error.
        calibration = np.tile(self.trajectory.home, (n,1))
        calibration[:, :3] += ctx.offsets @ rpy_matrix(initial.x_W[3:]).T
        return calibration

    def wrist_state(self, state, i):
        # Board-aligned control axes at this wrist point, before PE's fixed mounting rotation.
        eta, E, _, _ = rpy_chart(state.rotation @ self.context.grasp_rotations[i].T, self.aux_eta[i])
        self.aux_eta[i] = eta
        twist = state.jacobian @ state.velocity
        return np.r_[state.position, eta], np.r_[twist[:3], E @ twist[3:]]

    def task_references(self, states, obs):
        ref = self.trajectory.sample(self.time)
        dt = self.context.dt
        snapshots = [o.estimate() for o in self.desired_observers]
        for observer, js, pin in zip(self.desired_observers, self.observer_edges, self.pins, strict=True):
            observer.step([snapshots[j] for j in js], ref if pin else None, dt)
        nominal = [grasp_aux(d, lever) for d, lever in zip(snapshots, self.context.offsets, strict=True)]
        aux = stack(nominal)
        log = dict(desired_observer_error=np.stack(stack(snapshots),axis=1)-np.stack((ref.x_W,ref.dx_W,ref.ddx_W)),
                   nominal_grasp_aux=aux[0])
        targets = np.stack([(o.object_rotation @ n.internal_target.reshape(2,3).T).T.ravel()
                            for o,n in zip(obs,self.nodes,strict=True)])
        port = self.last_internal - targets
        log.update(internal_used=self.last_internal, force_time_used=self.last_solve_time, admittance_input=port,
                   stiffness=np.stack([f.K_3_i for f in self.filters]),energy=np.array([f.h_i for f in self.filters]))
        corrected = [f.step(n,*self.wrist_state(s,i),port[i],dt)
                     for i,(f,n,s) in enumerate(zip(self.filters,nominal,states,strict=True))]
        wrist = stack(corrected)
        log.update(corrected_grasp_aux=wrist[0],admittance_delta=wrist[0]-aux[0])
        return aux, wrist, log

    def after_step(self):
        sample = super().after_step()
        self.last_internal, self.last_solve_time = sample['internal_wrench'], sample['force_time']
        return sample

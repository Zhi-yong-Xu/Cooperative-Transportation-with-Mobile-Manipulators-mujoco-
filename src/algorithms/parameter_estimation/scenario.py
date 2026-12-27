"""参数辨识方案：装配四个控制节点，并在共享仿真循环中执行搬运。"""
import mujoco
import numpy as np

from ...collision_avoidance import ClearanceTask
from ...kinematics import rpy_chart, rpy_matrix
from ...registry import algorithm_registry
from ...trajectories.shared_transport import shared_transport
from .controllers.paper import PaperNode, ee_reference_frame
from .observers.paper import PaperAllocation
from .simulation.setup import initialize_paper
from .tools.geometry import rz, split_com_wrenches, wrench_to_com
from .tools.paper_dynamics import PaperRobotRegressor
from .tools.scene import load_scene


@algorithm_registry.register('parameter_estimation')
class ParameterEstimationScenario:
    load_model = staticmethod(load_scene)

    def __init__(self, model, cfg):
        self.model, self.data = model, mujoco.MjData(model)
        p = cfg['parameter_estimation']
        sim = cfg['simulation']
        self.control_every = sim['control_every_steps']
        if not isinstance(self.control_every, int) or self.control_every < 1:
            raise ValueError('control_every_steps must be a positive integer')
        # Use the configured plant inertias, rollers and welds.
        # Only controller estimates are initialized differently; do not generate plant perturbations here.
        self.context, self.robots, self.payload, regressors, origin = initialize_paper(
            model, self.data, cfg, regressor_factory=PaperRobotRegressor)
        ctx = self.context
        targets = np.asarray(p['internal_wrench_target_object'], dtype=float)
        if (targets.shape != (len(self.robots), 6) or not np.isfinite(targets).all()
                or not np.allclose(targets.sum(axis=0), 0., rtol=0., atol=1e-10)):
            raise ValueError('Internal targets require one 6D object-origin wrench per robot, summing to zero')
        eta0, *_ = rpy_chart(ctx.home_rotation)
        self.trajectory = shared_transport(np.r_[origin, eta0], cfg['trajectory'])
        self.default_duration = self.trajectory.end_time
        self.curve_duration = min(sim['duration'] or self.default_duration, self.default_duration)
        self.neighbors = [tuple(j-1 for j in js) for js in cfg['communication']['neighbors']]
        calibration = self.initialize_reference(cfg)
        self.clearance = ClearanceTask(model, self.robots, cfg['collision_avoidance'])
        self.nodes = [PaperNode(reg, off, rot, robot.read_state(read_weld=False), ref, p, share, target)
                      for robot, reg, off, rot, ref, share, target in zip(self.robots, regressors, ctx.offsets,
                            ctx.grasp_rotations, calibration, ctx.shares, targets, strict=True)]
        self.coupling_gain = p['cross_coupling_gain']
        self.board_angles = eta0

    def initialize_reference(self, cfg):
        ctx, p = self.context, cfg['parameter_estimation']
        # Eq. (21) formation geometry, calibrated at grasp_init; not queried from the plate in the loop.
        self.allocator = PaperAllocation(self.trajectory, ctx.offsets, self.neighbors, cfg['communication']['leader']-1,
                                         p['allocation_gain'], p['allocation_basis_gain'])
        return self.allocator.pose

    def task_references(self, states, obs):
        theta = self.allocator.theta.copy()
        aux = self.allocator.step(self.time, self.context.dt)
        return aux, aux, dict(trajectory_theta=theta, formation_error=self.allocator.last_formation_error)

    def reference_curve(self):
        return np.stack([self.trajectory.sample(t).x_W[:3] for t in np.linspace(0, self.curve_duration, 81)])

    def before_step(self, step):
        self.time = step * self.model.opt.timestep
        if step % self.control_every:
            return
        model, data, ctx = self.model, self.data, self.context
        mujoco.mj_forward(model, data)
        states = [robot.read_state(read_weld=False) for robot in self.robots]
        coordinate_maps = np.tile(np.eye(10), (len(states), 1, 1))
        for i, state in enumerate(states):
            coordinate_maps[i, :2, :2] = rz(state.heading)[:2, :2]
        ca_velocity, ca_acceleration = self.clearance.step(data, ctx.dt, coordinate_maps)
        obs = [node.observe(s) for node, s in zip(self.nodes, states)]
        dynamic_theta = np.stack([n.theta_d for n in self.nodes])
        kinematic_theta = np.stack([n.theta_k for n in self.nodes])
        internal_theta = np.stack([n.theta_id for n in self.nodes])
        aux, wrist, reference_log = self.task_references(states, obs)
        references = [ee_reference_frame(x, v, a, n.grasp_rotation, n.reference_eta)
                      for n, x, v, a in zip(self.nodes, *wrist, strict=True)]
        refs, rates, accs = (np.stack(block) for block in zip(*references))
        for n, x in zip(self.nodes, refs):
            n.reference_eta = x[3:].copy()
        observed = np.stack([node.xo for node in self.nodes])
        errors = observed - refs
        local_error_rate = np.stack([o.rate for o in obs]) - rates
        # Every node's current observer/reference derivative is available in this
        # synchronous simulation tick; differentiate (33) from the same samples.
        neighbor_error_rate = local_error_rate

        def couple(values, own, i):
            return self.coupling_gain * sum((own-values[j] for j in self.neighbors[i]), np.zeros(6))

        motion = [node.motion(s, ref, rate, acc, o, couple(errors, errors[i], i),
                              couple(neighbor_error_rate, local_error_rate[i], i), ctx.dt,
                              ca_velocity[i], ca_acceleration[i],
                              self.clearance.activation[i] * self.clearance.gradient[i],
                              self.clearance.activation_gradient_rate[i], base_ref=tuple(block[i] for block in aux))
                  for i, (node, s, ref, rate, acc, o) in enumerate(zip(self.nodes, states, refs, rates, accs, obs))]
        outputs = [node.torque(s, o, m, ctx.dt) for node, s, o, m in zip(self.nodes, states, obs, motion)]
        reports = [r.apply_command(u, s) for r, s, (u, _, _) in zip(self.robots, states, outputs)]

        # Query actual plate state/weld loads only for diagnostics, after this tick's command is fixed.
        board = self.payload.read_state()
        self.board_angles, *_ = rpy_chart(board.rotation, self.board_angles)
        target = self.trajectory.sample(self.time).x_W
        desired_grasps = np.tile(target, (len(self.nodes), 1))
        desired_grasps[:, :3] += ctx.offsets @ rpy_matrix(target[3:]).T
        # Gravity-only part of the estimated payload effort, with the same pre-update
        # wrist-frame masses/first moments and geometric Jacobians used for this command.
        # This diagnostic is not an extra feedforward term.
        g_up = -self.nodes[0].robot_regressor.gravity_W
        first_moment_W = np.einsum('nij,nj->ni', [s.rotation for s in states], dynamic_theta[:, 81:84])
        payload_gravity = np.c_[dynamic_theta[:, 80, None] * g_up, np.cross(first_moment_W, g_up)]
        payload_gravity_effort = ctx.shares[:, None] * np.einsum(
            'nij,ni->nj', [o.nominal_jacobian for o in obs], payload_gravity)
        actual_ee = np.stack([np.r_[s.position, n.eta] for s, n in zip(states, self.nodes)])
        observer_correction = -np.array([n.settings['alpha'] for n in self.nodes])[:, None] * (observed - actual_ee)
        self.sample = dict(active=True, pose=np.r_[board.position, self.board_angles],
                           reference=target,
                           base_xy=np.stack([s.base_position[:2] for s in states]),
                           task_allocation_error=aux[0] - desired_grasps,
                           synchronization_error=np.stack([errors[i]-errors[j]
                                                           for i, js in enumerate(self.neighbors) for j in js]),
                           primary_task_error=np.stack([n.primary_error for n in self.nodes]),
                           subtask_error=np.stack([n.subtask_error for n in self.nodes]),
                           subtask_min_singular_value=np.array([n.subtask_min_singular_value for n in self.nodes]),
                           wheel_slip_rad_s=np.stack([s.wheel_slip for s in states]),
                           arm_saturated=[r.saturated[4:].any() for r in reports],
                           wheel_saturated=[r.saturated[:4].any() for r in reports],
                           arm_torque=np.stack([data.ctrl[r.arm_u] for r in self.robots]),
                           wheel_torque=np.stack([r.wheel_torque for r in reports]),
                           requested=np.stack([u for u, _, _ in outputs]),
                           dynamic_theta=dynamic_theta,
                           payload_gravity_effort=payload_gravity_effort,
                           dynamic_model_torque=np.stack([n.dynamic_model_torque for n in self.nodes]),
                           sliding=np.stack([n.sliding for n in self.nodes]),
                           dynamic_theta_rate=np.stack([dd for _, dd, _ in outputs]),
                           kinematic_theta=kinematic_theta,
                           internal_target_W=np.stack([n.internal_target_W for n in self.nodes]),
                           internal_feedforward=np.stack([n.internal_feedforward for n in self.nodes]),
                           internal_torque=np.stack([n.internal_torque for n in self.nodes]),
                           internal_theta=internal_theta,
                           internal_theta_rate=np.stack([n.theta_id_rate for n in self.nodes]),
                           **reference_log,
                           desired_ee=refs, observed_ee=observed,
                           arm_position=np.stack([s.joints for s in states]),
                           actual_wrist_position=actual_ee[:, :3],
                           wrist_rate_residual=np.stack([o.rate - n.wrist_velocity_command for o, n in zip(obs, self.nodes)]),
                           wrist_rate_sliding=np.stack([o.jacobian @ n.sliding for o, n in zip(obs, self.nodes)]),
                           wrist_rate_allocation=np.stack([o.jacobian @ m[0] - n.wrist_velocity_command
                                                          for o, m, n in zip(obs, motion, self.nodes)]),
                           wrist_rate_observer=observer_correction,
                           robust_gain=np.array([kr for _, _, kr in outputs]),
                           **self.clearance.diagnostics())

    def grasp_loads(self):
        welds = np.stack([r._read_weld_wrench() for r in self.robots])
        com = self.data.xipos[self.robots[0].payload_body]
        com_wrenches = wrench_to_com(welds, [self.data.site_xpos[r.site]-com for r in self.robots])
        total, internal = split_com_wrenches(com_wrenches, self.context.shares)
        return welds, com_wrenches, total, internal

    def after_step(self):
        # Read this tick's solved reaction, not mj_forward's pre-command reaction.
        welds, com_wrenches, total, internal = self.grasp_loads()
        return dict(self.sample, time=self.time, force_time=self.time,
                    wrench_at_com=com_wrenches, internal_wrench=internal, interaction_wrench=welds,
                    load_share_vertical=com_wrenches[:, 2], target_load_share_vertical=self.context.shares * total[2])

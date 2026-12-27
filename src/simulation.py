"""单一物理循环：刷新 → 控制/写执行器 → 一次积分 → 读求解力 → 日志/画面。"""
from contextlib import nullcontext
from time import perf_counter, sleep

import mujoco
import mujoco.viewer
import numpy as np

from . import algorithms  # 导入时完成算法注册
from .analysis import Recorder
from .contact_audit import ContactAudit
from .registry import algorithm_registry
from .visualization import SceneSnapshots, draw_reference


class Simulator:
    def __init__(self, cfg):
        self.cfg = cfg
        self.settings = sim = cfg['simulation']
        cls = algorithm_registry.resolve(cfg['algorithm']['type'])
        load_model = getattr(cls, 'load_model', mujoco.MjModel.from_xml_path)
        self.model = model = load_model(sim['model'])
        if model.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4:
            raise ValueError('需要单阶段积分器，以保持求解载荷时间定义')
        if sim.get('timestep') is not None:
            model.opt.timestep = float(sim['timestep'])
        self.dt = float(model.opt.timestep)
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError('模型时间步长必须为正有限值')
        self.algorithm = cls(model, cfg)
        self.data = self.algorithm.data
        duration = self.algorithm.default_duration if sim['duration'] is None else sim['duration']
        self.steps = round(duration / self.dt)
        if self.steps < 1:
            raise ValueError('仿真时长不足一个物理步')

    def run(self, *, on_state=None):
        """可选只读观察口：初态及每次求解/记录后通知，不参与控制。"""
        model, data, alg, dt = self.model, self.data, self.algorithm, self.dt
        step = 0
        status = 'completed'
        recorder = Recorder(self.cfg, self.steps, alg.trajectory)
        contacts = ContactAudit(model)
        contacts.observe(data, float(data.time), initial=True)
        render_every = max(1, round(1. / (self.settings['render_hz'] * dt)))
        gui = mujoco.viewer.launch_passive(model, data) if self.settings['viewer'] else nullcontext(None)
        times = self.cfg['logging'].get('snapshot_times_s', []) if self.cfg['logging']['plots'] else []
        snapshots = SceneSnapshots(model, times)
        try:
            with gui as viewer, snapshots:
                snapshots.capture(data)
                if on_state is not None:
                    on_state(data)
                curve = alg.reference_curve() if viewer is not None else None
                started = perf_counter()
                while step < self.steps and (viewer is None or viewer.is_running()):
                    before = float(data.time)
                    alg.before_step(step)
                    if not np.isfinite(data.ctrl).all():
                        raise FloatingPointError(f'Nonfinite actuator command at t={before:g}')
                    mujoco.mj_step(model, data)
                    if (abs(data.time - before - dt) > .5 * dt or not np.isfinite(data.qpos).all()
                            or not np.isfinite(data.qvel).all()):
                        raise FloatingPointError(f'Invalid MuJoCo step at t={before:g}')
                    # No mj_forward, viewer.sync, or other physics call before reading solved wrenches.
                    sample = alg.after_step()
                    events = contacts.observe(data, before)
                    sample['extra_contact'] = bool(events)
                    recorder.observe(step, sample)
                    snapshots.capture(data)
                    if on_state is not None:
                        on_state(data)
                    step += 1
                    if viewer is not None and ((step - 1) % render_every == 0 or step == self.steps):
                        draw_reference(viewer, sample['reference'][:3], curve, sample['pose'][:3])
                        viewer.sync()
                        if self.settings['realtime']:
                            sleep(max(0., started + data.time - perf_counter()))
                if step != self.steps:
                    status = 'viewer_closed'
        except KeyboardInterrupt:
            status = 'interrupted'
        except FloatingPointError as error:
            status = 'invalid_physics'
            print(error, flush=True)
        contact_summary = contacts.summary()
        counts = ', '.join(f"{name}={entry['steps']}" for name, entry in contact_summary.items())
        print(f'Contact steps: {counts}', flush=True)
        directory = recorder.save(status, step, float(data.time), contact_summary)
        if directory is not None:
            snapshots.save(directory)
        return directory, status

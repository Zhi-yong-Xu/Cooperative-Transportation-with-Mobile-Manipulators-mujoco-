"""Record full-rate metrics and generate plots from saved samples."""
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import yaml


def tracking_residual_windows(log, trajectory_end, simulated_end):
    """Signed board residuals on logged samples, separate from whole-run RMS.

    The paper trajectory holds its final pose only *after* trajectory_end.
    Do not label the moving tail or an incomplete run as a stationary test.
    """
    t = np.asarray(log['time'])
    ref = np.asarray(log['reference'])
    err = np.asarray(log['pose']) - ref
    eps = 1.e-9  # MuJoCo accumulates time; reference time uses step * dt.
    if simulated_end + eps < trajectory_end:
        return {}
    windows = [('transport_tail', max(0., trajectory_end - 5.), trajectory_end)]
    if simulated_end + eps >= trajectory_end + 2.:
        windows.append(('fixed_reference_tail', simulated_end - 2., simulated_end))
    if simulated_end + eps >= trajectory_end + 5.:
        windows.append(('fixed_reference_last_5s', simulated_end - 5., simulated_end))
    result = {}
    for name, start, end in windows:
        use = (t >= start - eps) & (t < end - eps)
        if np.count_nonzero(use) < 2:
            continue
        if name.startswith('fixed_reference') and not np.allclose(ref[use], ref[use][0], atol=1.e-12, rtol=0.):
            continue
        xyz = err[use, :3] * 1000.
        centered_time = t[use] - t[use].mean()
        drift = centered_time @ xyz / (centered_time @ centered_time)
        rpy = err[use, 3:]
        norm = np.linalg.norm(xyz, axis=1)
        result[name] = dict(window_s=[float(start), float(end)], samples=int(use.sum()),
                            xyz_signed_mean_mm=xyz.mean(axis=0).tolist(), xyz_slope_mm_s=drift.tolist(),
                            position_mean_norm_mm=float(norm.mean()), position_peak_norm_mm=float(norm.max()),
                            rpy_mean_abs_deg=np.rad2deg(np.abs(np.arctan2(np.sin(rpy), np.cos(rpy)))).mean(axis=0).tolist())
        # Keep the signed per-arm means: averaging opposing arms first can hide a conflict.
        if 'wrist_rate_residual' in log:
            terms = {k: log['wrist_rate_' + k][use] for k in ('sliding', 'allocation', 'observer', 'residual')}
            result[name]['wrist_rate_xyz_mean_by_arm_m_s'] = {
                k: signals[..., :3].mean(axis=0).tolist() for k, signals in terms.items()}
            mismatch = terms['residual'] - terms['sliding'] - terms['allocation'] - terms['observer']
            result[name]['wrist_rate_identity_peak_abs_by_axis'] = np.abs(mismatch).max(axis=(0, 1)).tolist()
    return result


class Recorder:
    def __init__(self, cfg, steps, trajectory):
        self.cfg = cfg
        self.trajectory = trajectory
        self.records = []
        # Preserve signed wrench transients even when the general logger is decimated.
        self.force_times = np.empty(steps)
        self.wrench_at_com = np.empty((steps, 4, 6))
        self.internal_wrench = np.empty_like(self.wrench_at_com)
        self.admittance_history = {}
        self.count = self.arm_hits = self.wheel_hits = 0
        self.sum_sq = np.zeros(3)
        self.orientation_sum_sq = np.zeros(3)
        self.wrench_sq = np.zeros(2)
        self.solved_balance_peak = np.zeros(6)
        self.first_contact = None
        self.minimum_base_distance = float('inf')
        self.latest = None
        self.latest_step = -1
        self.peak_position_error = 0.
        self.last_position_error = None
        self.extra_contacts = 0
        self.interaction_sq = None
        self.wheel_slip_sq = 0.
        self.peak_torque = {k: 0. for k in ('arm_torque', 'wheel_torque')}
        self.ca_margin_minimum_lower_bound = float('inf')
        self.ca_margin_minimum_measured = float('inf')
        self.ca_censored_robot_samples = 0

    def observe(self, step, sample):
        self.force_times[step] = sample['force_time']
        self.wrench_at_com[step] = sample['wrench_at_com']
        self.internal_wrench[step] = sample['internal_wrench']
        if 'admittance_input' in sample:
            if not self.admittance_history:
                for key in ('internal_used', 'force_time_used', 'stiffness', 'energy'):
                    self.admittance_history[key] = np.empty((len(self.force_times), *np.shape(sample[key])))
            for key, history in self.admittance_history.items():
                history[step] = sample[key]
        active = sample['active']
        if active:
            error = np.asarray(sample['pose']) - np.asarray(sample['reference'])
            angle_error = np.arctan2(np.sin(error[3:]), np.cos(error[3:]))
            self.sum_sq += error[:3]**2
            self.orientation_sum_sq += angle_error**2
            self.last_position_error = float(np.linalg.norm(error[:3]))
            self.peak_position_error = max(self.peak_position_error, self.last_position_error)
            if 'base_xy' in sample:
                p = np.asarray(sample['base_xy'])
                i, j = np.triu_indices(len(p), k=1)
                self.minimum_base_distance = min(self.minimum_base_distance,
                                                 np.linalg.norm(p[i] - p[j], axis=1).min())
            w = sample['internal_wrench']
            self.wrench_sq += [np.mean(np.sum(w[:, :3]**2, axis=1)),
                               np.mean(np.sum(w[:, 3:]**2, axis=1))]
            self.solved_balance_peak = np.maximum(self.solved_balance_peak, np.abs(w.sum(axis=0)))
            self.arm_hits += np.mean(sample['arm_saturated'])
            self.wheel_hits += np.mean(sample['wheel_saturated'])
            if 'interaction_wrench' in sample:
                wrench = sample['interaction_wrench']
                sq = np.column_stack((np.sum(wrench[:, :3]**2, axis=1),
                                      np.sum(wrench[:, 3:]**2, axis=1)))
                self.interaction_sq = sq if self.interaction_sq is None else self.interaction_sq + sq
            if 'wheel_slip_rad_s' in sample:
                self.wheel_slip_sq += np.mean(sample['wheel_slip_rad_s']**2)
            for key in self.peak_torque:
                self.peak_torque[key] = max(self.peak_torque[key], float(np.max(np.abs(sample[key]))))
            if 'ca_margin_m' in sample:
                margins = np.asarray(sample['ca_margin_m'], dtype=float)
                censored = np.asarray(sample['ca_margin_is_lower_bound'], dtype=bool)
                if margins.shape != censored.shape:
                    raise ValueError('CA margins and lower-bound flags must have matching shapes')
                self.ca_margin_minimum_lower_bound = min(
                    self.ca_margin_minimum_lower_bound, float(np.min(margins)))
                exact = margins[~censored]
                if exact.size:
                    self.ca_margin_minimum_measured = min(
                        self.ca_margin_minimum_measured, float(np.min(exact)))
                self.ca_censored_robot_samples += int(np.count_nonzero(censored))
            self.count += 1
            if sample['extra_contact']:
                self.extra_contacts += 1
                if self.first_contact is None:
                    self.first_contact = float(sample['time'])
        if step % self.cfg['logging']['sample_every'] == 0:
            self.records.append({k: np.array(v, copy=True) for k, v in sample.items()})
            self.latest_step = step
        self.latest = sample

    def save(self, status, steps, time, contacts):
        if self.latest is None:
            return None
        if self.latest_step != steps - 1:
            self.records.append({k: np.array(v, copy=True) for k, v in self.latest.items()})
        options = self.cfg['logging']
        parent = Path(options['output']) / self.cfg['name']
        directory = parent / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        directory.mkdir(parents=True, exist_ok=False)
        log = {key: np.asarray([sample[key] for sample in self.records]) for key in self.records[0]}
        history = dict(time=self.force_times[:steps], wrench_at_com=self.wrench_at_com[:steps],
                       internal_wrench=self.internal_wrench[:steps])
        history.update({k: v[:steps] for k, v in self.admittance_history.items()})
        np.savez_compressed(directory / 'internal_wrench_full_rate.npz', **history)
        np.savez_compressed(directory / 'transport.npz', **log)
        (directory / 'config_used.yaml').write_text(yaml.safe_dump(self.cfg, allow_unicode=True, sort_keys=False),
                                                     encoding='utf-8')
        summary = dict(status=status, physics_steps=steps, simulated_seconds=time,
                       contacts=contacts,
                       collision_free_run=(status == 'completed' and not any(
                           c['initial_pairs'] or c['steps'] for c in contacts.values())),
                       transport_steps=self.count, saved_samples=len(self.records),
                       first_extra_contact_s=self.first_contact, extra_contact_steps=self.extra_contacts,
                       min_base_distance_m=float(self.minimum_base_distance)
                       if np.isfinite(self.minimum_base_distance) else None)
        if status == 'completed':
            end = self.trajectory.end_time
            summary['board_pose_residual'] = tracking_residual_windows(log, end, time)
            start = self.trajectory.duration - self.trajectory.brake_lead
            if self.trajectory.brake_lead and time + 1.e-9 >= end and history['time'][-1] >= start:
                # Include the hold: a post-braking impact must not escape the peak metric.
                mask = history['time'] >= start - 1.e-9
                loads = history['internal_wrench'][mask]
                forces = np.linalg.norm(loads[..., :3], axis=-1)
                it, arm = np.unravel_index(np.argmax(forces), forces.shape)
                summary['braking_and_hold'] = dict(
                    window_s=[start, time], peak_single_arm_force_N=float(forces[it, arm]),
                    force_peak_time_s=float(history['time'][mask][it]), force_peak_robot=int(arm + 1),
                    peak_single_arm_moment_Nm=float(np.linalg.norm(loads[..., 3:], axis=-1).max()))
        if self.admittance_history and steps:
            internal, times = history['internal_wrench'], history['time']
            tail = times >= max(0., time - 5. - 1.e-9)
            summary['admittance_audit'] = dict(
                sample_count=int(steps), tail_samples=int(tail.sum()),
                max_feedback_difference_after_reset=float(np.max(np.abs(
                    history['internal_used'][1:] - internal[:-1]), initial=0.)),
                max_feedback_time_difference_after_reset_s=float(np.max(np.abs(
                    history['force_time_used'][1:] - times[:-1]), initial=0.)),
                tail_abs_peak_internal=np.abs(internal[tail]).max(axis=(0, 1)).tolist(),
                tail_signed_mean_by_arm=internal[tail].mean(axis=0).tolist(),
                stiffness_nondecreasing=bool(np.all(np.diff(history['stiffness'], axis=0) >= 0.)),
                energy_range_J=[float(history['energy'].min()), float(history['energy'].max())])
        if np.isfinite(self.ca_margin_minimum_lower_bound):
            summary.update(ca_minimum_margin_lower_bound_m=float(self.ca_margin_minimum_lower_bound),
                           ca_minimum_measured_margin_m=float(self.ca_margin_minimum_measured)
                           if np.isfinite(self.ca_margin_minimum_measured) else None,
                           ca_censored_robot_samples=self.ca_censored_robot_samples)
        if self.count:
            summary.update({key + '_peak_Nm': value for key, value in self.peak_torque.items()})
            position_axes = np.sqrt(self.sum_sq / self.count)
            orientation_axes = np.sqrt(self.orientation_sum_sq / self.count)
            wrench_rms = np.sqrt(self.wrench_sq / self.count)
            summary.update(position_axis_rms_cm=(100 * position_axes).tolist(),
                           position_rms_cm=float(100 * np.linalg.norm(position_axes)),
                           position_peak_cm=100 * self.peak_position_error,
                           position_final_cm=100 * self.last_position_error,
                           orientation_axis_rms_deg=np.rad2deg(orientation_axes).tolist(),
                           arm_saturation_pct=float(100 * self.arm_hits / self.count),
                           wheel_saturation_pct=float(100 * self.wheel_hits / self.count),
                           internal_force_rms_N=float(wrench_rms[0]),
                           internal_moment_rms_Nm=float(wrench_rms[1]))
            # Preserve the legacy RMS fields; document the distinct measurement and aggregation.
            summary['solved_load_residual_at_com'] = dict(
                per_robot_force_rms_N=float(wrench_rms[0]), per_robot_moment_rms_Nm=float(wrench_rms[1]),
                max_abs_sum_force_xyz_N=self.solved_balance_peak[:3].tolist(),
                max_abs_sum_moment_xyz_Nm=self.solved_balance_peak[3:].tolist())
        if self.interaction_sq is not None:
            summary['wrist_interaction_rms_N_Nm'] = np.sqrt(self.interaction_sq / self.count).tolist()
        if self.count and 'wheel_slip_rad_s' in self.latest:
            summary['wheel_slip_rms_rad_s'] = float(np.sqrt(self.wheel_slip_sq / self.count))
        if 'mass_estimate' in self.latest and np.isfinite(self.latest['mass_estimate']):
            summary['final_mass_estimate_kg'] = float(self.latest['mass_estimate'])
        (directory / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
                                                encoding='utf-8')
        if options['plots']:
            plot(log, directory, options['show_plots'], wrench_history=history)
        if self.count:
            print(f"XYZ RMS {summary['position_rms_cm']:.3f} cm | orientation RMS "
                  f"{np.linalg.norm(summary['orientation_axis_rms_deg']):.3f} deg | arm/wheel saturation "
                  f"{summary['arm_saturation_pct']:.2f}%/{summary['wheel_saturation_pct']:.2f}% | "
                  f"extra contact {self.first_contact}", flush=True)
        return directory


def plot(log, directory, show, *, wrench_history=None):
    import matplotlib.pyplot as plt

    XYZ_RPY = ('X', 'Y', 'Z', 'Roll', 'Pitch', 'Yaw')
    WRENCH = ('Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz')
    pose, ref, time, wrench = (log[k] for k in ('pose', 'reference', 'time', 'internal_wrench'))
    robots = [f'R{i + 1}' for i in range(wrench.shape[1])]

    def save(fig, filename):
        fig.savefig(directory / filename, dpi=150)
        if not show:
            plt.close(fig)

    def panels(values, filename, title, labels=robots, kind='pose_error', indices=None, styles=None, times=time):
        values = np.asarray(values)
        if values.ndim == 2:
            values = values[:, None, :]
        components, xyz_unit, rpy_unit = {
            'pose_error': (XYZ_RPY, 'cm', 'deg'),
            'pose': (XYZ_RPY, 'm', 'deg'),
            'velocity': (XYZ_RPY, 'm/s', 'deg/s'),
            'acceleration': (XYZ_RPY, 'm/s²', 'deg/s²'),
            'wrench': (WRENCH, 'N', 'N m'),
            'offset': (XYZ_RPY, 'm', 'deg'),
        }[kind]
        indices = tuple(range(values.shape[-1])) if indices is None else indices
        ncols = 2 if len(indices) % 2 == 0 else 1
        fig, axes = plt.subplots(len(indices)//ncols, ncols, figsize=(11, 2.5*len(indices)//ncols),
                                 sharex=True, squeeze=False, layout='constrained')
        for ax, j in zip(axes.flat, indices):
            v = values[:, :, j]
            if j < 3 and kind == 'pose_error':
                v = 100 * v
            elif j >= 3 and kind != 'wrench':
                v = np.rad2deg(np.arctan2(np.sin(v), np.cos(v)) if kind == 'pose_error' else v)
            for i, label in enumerate(labels):
                ax.plot(times, v[:, i], '-' if styles is None else styles[i], label=label, linewidth=1.)
            ax.set_ylabel(f'{components[j]} [{xyz_unit if j < 3 else rpy_unit}]')
            ax.grid(alpha=.25)
        for ax in axes[-1]:
            ax.set_xlabel('Time [s]')
        axes[0, 0].legend(ncol=min(4, len(labels)))
        fig.suptitle(title)
        save(fig, filename)

    def signal(values, filename, title, ylabel, labels=robots):
        fig, ax = plt.subplots(figsize=(10, 4.5), layout='constrained')
        for v, label in zip(np.asarray(values).reshape(len(time), -1).T, labels):
            ax.plot(time, v, label=label, linewidth=1.)
        ax.set(xlabel='Time [s]', ylabel=ylabel, title=title)
        ax.grid(alpha=.25)
        ax.legend(ncol=min(4, len(labels)))
        save(fig, filename)

    fig = plt.figure(figsize=(8, 6), layout='constrained')
    ax = fig.add_subplot(projection='3d')
    ax.plot(*ref[:, :3].T, '--', label='Reference')
    ax.plot(*pose[:, :3].T, label='Actual')
    ax.set(xlabel='X [m]', ylabel='Y [m]', zlabel='Z [m]'); ax.legend()
    save(fig, 'trajectory.png')

    fig, ax = plt.subplots(figsize=(8, 6), layout='constrained')
    ax.plot(ref[:, 0], ref[:, 1], '--', label='Reference')
    ax.plot(pose[:, 0], pose[:, 1], label='Actual')
    ax.set(xlabel='X [m]', ylabel='Y [m]'); ax.axis('equal'); ax.grid(alpha=.25); ax.legend()
    save(fig, 'trajectory_xy.png')

    panels(pose - ref, 'trajectory_error_6d.png', 'Object tracking error (actual minus reference)', ['Object'])
    panels(np.stack((pose, ref), axis=1), 'trajectory_tracking_6d.png', 'Object pose tracking',
           ['Actual', 'Reference'], kind='pose', styles=('-', '--'))
    wt, wi = (time, wrench) if wrench_history is None else (wrench_history['time'], wrench_history['internal_wrench'])
    with plt.rc_context({'agg.path.chunksize': 10000}):
        panels(wi, 'internal_wrench_6d.png', 'Signed internal wrench per robot at the board COM',
               kind='wrench', times=wt)
        panels(wi.sum(axis=1), 'solved_internal_wrench_sum_6d.png', 'Signed internal wrench summed over robots',
               ['Robot sum'], kind='wrench', times=wt)
    if 'base_error_W' in log:
        fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout='constrained')
        for j, (ax, unit) in enumerate(zip(axes, ('X [cm]', 'Y [cm]', 'Yaw [deg]'))):
            e = log['base_error_W'][:, :, j]
            ax.plot(time, 100 * e if j < 2 else np.rad2deg(e), linewidth=1.)
            ax.set_ylabel(unit)
            ax.grid(alpha=.25)
        axes[0].legend(robots, ncol=4)
        axes[-1].set_xlabel('Time [s]')
        fig.suptitle('Planar base tracking error: measured minus local target')
        save(fig, 'base_tracking_error_3d.png')
    if 'arm_joint_position_rad' in log:
        arm = log['arm_joint_position_rad']
        delta = np.rad2deg(arm - arm[0])  # continuous MJCF angles, no modulo 360
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True, layout='constrained')
        for i, ax in enumerate(axes.flat):
            ax.plot(time, delta[:, i], linewidth=1.)
            ax.set(title=robots[i], xlabel='Time [s]', ylabel='Change [deg]')
            ax.grid(alpha=.25)
        axes.flat[0].legend([f'J{j}' for j in range(1, 8)], ncol=4)
        fig.suptitle('Arm joint displacements from the grasp keyframe')
        save(fig, 'arm_posture_7d.png')
    if 'ca_margin_m' in log:
        fig, ax = plt.subplots(figsize=(10, 4.5), layout='constrained')
        margins = np.asarray(log['ca_margin_m'])
        lower_bound = np.asarray(log['ca_margin_is_lower_bound'], dtype=bool)
        for i, label in enumerate(robots):
            ax.plot(time, margins[:, i], label=label, linewidth=1.)
            mask = lower_bound[:, i]
            if np.any(mask):
                ax.scatter(time[mask], margins[mask, i], marker='v', s=12,
                           label=f'{label}: lower bound (CA inactive)')
        ax.axhline(0., color='black', linestyle='--', linewidth=1., label='Safety boundary')
        ax.set(xlabel='Time [s]', ylabel='Clearance margin [m]',
               title='Minimum clearance margin (lower-bound markers mean CA inactive)')
        ax.grid(alpha=.25)
        ax.legend(ncol=2)
        save(fig, 'ca_safety_margin.png')
    if 'interaction_wrench' in log:
        panels(log['interaction_wrench'], 'interaction_wrench_6d.png', 'End-effector interaction wrench', kind='wrench')

    if 'load_share_vertical' in log:
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout='constrained')
        for key, label, ax in zip(('load_share_vertical', 'target_load_share_vertical'),
                                  ('Measured Fz [N]', 'Allocated Fz [N]'), axes):
            ax.plot(time, log[key]); ax.set_ylabel(label); ax.legend(robots, ncol=4); ax.grid(alpha=.25)
        axes[-1].set_xlabel('Time [s]')
        save(fig, 'load_sharing_vertical.png')

    if 'primary_task_error' in log:
        panels(log['primary_task_error'], 'primary_task_error_6d.png', 'Coupled primary task error')
        base = log['subtask_error']
        base_6d = np.zeros((*base.shape[:-1], 6))
        base_6d[..., [0, 1, 5]] = base
        panels(base_6d, 'subtask_error.png', 'Base motion subtask error', indices=(0, 1, 5))
        if 'subtask_min_singular_value' in log:
            signal(log['subtask_min_singular_value'], 'subtask_min_singular_value.png',
                   'Minimum singular value of the projected subtask Jacobian (Fig. 5)', 'Minimum singular value')
        panels(log['task_allocation_error'], 'formation_error_6d.png', 'Allocation error relative to ideal formation reference')
        panels(log['observed_ee'] - log['desired_ee'], 'cooperative_tracking_error_6d.png', 'Cooperative end-effector tracking error')
        edges = [f'Edge {i + 1}' for i in range(log['synchronization_error'].shape[1])]
        panels(log['synchronization_error'], 'synchronization_error_6d.png', 'Pairwise differences of local tracking error', edges)

    if 'desired_observer_error' in log:
        for i, name in enumerate(('position', 'velocity', 'acceleration')):
            panels(log['desired_observer_error'][:, :, i], f'desired_observer_{name}_error_6d.png',
                   f'Desired trajectory observer {name} error', kind='pose_error' if i == 0 else name)
    if 'energy' in log:
        signal(log['energy'], 'energy_tank.png', 'Virtual energy tank level', 'Energy [J]')
    if show:
        plt.show()

"""Shared transport references with analytic derivatives and allocation bases."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PoseReference:
    """World position/RPY and their first two coordinate derivatives."""
    x_W: np.ndarray
    dx_W: np.ndarray
    ddx_W: np.ndarray


class PaperTrajectory:
    """Section IV-B path, optionally translated to start at the platform keyframe."""
    def __init__(self, params, initial=None):
        self.duration = params['duration']
        self.height_scale = float(params.get('height_scale', 1.))
        self.base_height = float(params.get('base_height_m', .7))
        self.yaw_amplitude = float(params.get('yaw_amplitude_rad', .4))
        if (not np.isfinite(self.height_scale) or self.height_scale <= 0.
                or not np.isfinite(self.base_height)
                or not np.isfinite(self.yaw_amplitude)):
            raise ValueError('paper trajectory parameters must be finite and height_scale positive')
        self.height_W = self.base_height * self.height_scale
        nominal_home = np.array([0., 1., .7, 0., 0., self.yaw_amplitude])
        self.offset = (np.zeros(6) if initial is None else
                       np.asarray(initial, dtype=float) - nominal_home)
        # Height scaling defines the world-space target independently of the
        # physical keyframe; changing the grasp posture must not scale it twice.
        self.offset[2] = 0.
        self.home = self.offset + nominal_home
        self.home[2] = self.height_W

    def basis(self, time):
        """Known harmonic functions for the parameter-estimation allocator."""
        t = np.clip(time, 0., self.duration)
        f = np.array([np.sin(t), t, np.cos(.3*t) - 1., np.cos(t) - 1.])
        df = np.array([np.cos(t), 1., -.3*np.sin(.3*t), -np.sin(t)])
        ddf = np.array([-np.sin(t), 0., -.09*np.cos(.3*t), -np.cos(t)])
        if time < 0. or time > self.duration:
            df[:] = 0.
            ddf[:] = 0.
        return f, df, ddf

    def sample_arrays(self, time):
        ref = self.sample(time)
        return ref.x_W, ref.dx_W, ref.ddx_W

    def sample(self, t_transport):
        t = np.clip(t_transport, 0., self.duration)
        x_W = self.offset + np.array([.1*np.sin(t)+.2*t, np.cos(.3*t), .7, 0., 0.,
                                      self.yaw_amplitude*np.cos(t)])
        x_W[2] = self.height_W
        if t_transport < 0. or t_transport > self.duration:
            return PoseReference(x_W, np.zeros(6), np.zeros(6))
        dx_W = np.array([.1*np.cos(t)+.2, -.3*np.sin(.3*t), 0., 0., 0.,
                         -self.yaw_amplitude*np.sin(t)])
        ddx_W = np.array([-.1*np.sin(t), -.09*np.cos(.3*t), 0., 0., 0.,
                          -self.yaw_amplitude*np.cos(t)])
        return PoseReference(x_W, dx_W, ddx_W)


def shared_transport(home, settings):
    """Build the configured common reference for either paper controller."""
    if settings['kind'] == 'paper':
        initial = home if settings.get('align_initial_pose', False) else None
        return PaperTrajectory(settings, initial)
    raise ValueError(f"Unsupported shared trajectory kind: {settings['kind']}")

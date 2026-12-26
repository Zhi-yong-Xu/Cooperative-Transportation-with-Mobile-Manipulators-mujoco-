"""Trajectory overlay and offscreen scene snapshots."""
import mujoco
import numpy as np


def draw_reference(viewer, target, curve, follow):
    with viewer.lock():
        if follow is not None:
            viewer.cam.lookat[:] = follow
        scene = viewer.user_scn
        scene.ngeom = 0
        for a, b in zip(curve[:-1], curve[1:]):
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
                               np.eye(3).ravel(), np.array([.2, .85, .95, .55]))
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, 3., a, b)
            scene.ngeom += 1
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                           np.full(3, .027), target, np.eye(3).ravel(), np.array([1., .45, .12, .9]))
        scene.ngeom += 1


class SceneSnapshots:
    """Capture the current simulated scene at configured physical times."""
    def __init__(self, model, times):
        self.model = model
        self.times = np.asarray(times, dtype=float)
        if (not np.isfinite(self.times).all() or np.any(self.times < 0.)
                or np.any(np.diff(self.times) <= 0.)):
            raise ValueError('snapshot_times_s must be finite, nonnegative and strictly increasing')
        self.frames = []
        self.renderer = None
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = [0., 0., .5]
        self.camera.distance = 7.
        self.camera.azimuth = 135.
        self.camera.elevation = -30.

    def __enter__(self):
        if len(self.times):
            self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.renderer is not None:
            self.renderer.close()

    def capture(self, data):
        index = len(self.frames)
        if index < len(self.times) and data.time + .5*self.model.opt.timestep >= self.times[index]:
            self.renderer.update_scene(data, camera=self.camera)
            self.frames.append((float(data.time), self.renderer.render().copy()))

    def save(self, directory):
        if not self.frames:
            return
        import matplotlib.pyplot as plt
        rows = (len(self.frames) + 2) // 3
        fig, axes = plt.subplots(rows, 3, figsize=(15, 4*rows), squeeze=False, layout='constrained')
        for ax in axes.flat:
            ax.axis('off')
        for ax, (time, image) in zip(axes.flat, self.frames):
            ax.imshow(image)
            ax.set_title(f't = {time:g} s')
        fig.savefig(directory / 'scene_snapshots.png', dpi=150)
        plt.close(fig)

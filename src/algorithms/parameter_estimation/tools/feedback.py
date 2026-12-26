"""Shared nominal kinematics buffer, refreshed by robot adapters."""
import mujoco as mj


class NominalKinematics:
    def __init__(self, model):
        self.model = model
        self.data = mj.MjData(model)
        self._time = None

    def refresh(self, measured_data):
        # Four adapters share this buffer and sample once at each simulation time.
        if measured_data.time == self._time:
            return
        self.data.qpos[:], self.data.qvel[:] = measured_data.qpos, measured_data.qvel
        mj.mj_kinematics(self.model, self.data)
        mj.mj_comPos(self.model, self.data)
        mj.mj_comVel(self.model, self.data)
        self._time = measured_data.time

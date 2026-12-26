"""Model initialization and the immutable geometry passed to controller factories."""
import copy
from dataclasses import dataclass
import mujoco as mj
import numpy as np

from ..tools.dynamics import body_groups
from ..tools.feedback import NominalKinematics
from ..tools.scene import MujocoPayload, Robot, reset


@dataclass(frozen=True)
class PlantContext:
    dt: float
    shares: np.ndarray
    offsets: np.ndarray
    grasp_rotations: np.ndarray
    home_rotation: np.ndarray


def configure_plant(model, data, robots, plant):
    for robot, scales in zip(robots, plant['robot_inertia_scales']):
        for group, scale in zip(body_groups(model, robot), scales):
            model.body_mass[group] *= scale
            model.body_inertia[group] *= scale
    obj = model.body('grasped_object').id
    model.body_inertia[obj, :2] *= plant['payload_mass_kg'] / model.body_mass[obj]
    model.body_inertia[obj, 2] *= plant['payload_yaw_inertia_scale']
    if np.any(2 * model.body_inertia[obj] > model.body_inertia[obj].sum()):
        raise ValueError('Payload mass and Izz scales violate the inertia triangle inequality')
    model.body_mass[obj] = plant['payload_mass_kg']
    mj.mj_setConst(model, data)
    reset(model, data)


def initialize_paper(model, data, config, *, regressor_factory):
    """Build the unchanged Mecanum/Panda plant for Ren's paper controller."""
    sim, plant = config['simulation'], config['plant']
    for j in range(model.njnt):
        if '_slipping_' in model.joint(j).name:
            model.dof_damping[model.jnt_dofadr[j]] = plant['roller_damping']
    welds = model.eq_type == mj.mjtEq.mjEQ_WELD
    model.eq_solref[welds] = plant['weld_solref']
    model.eq_solimp[welds] = plant['weld_solimp']
    model.eq_data[welds, mj.mjNEQDATA - 1] = plant['weld_torquescale_m']
    reset(model, data)
    robots = tuple(Robot(model, data, i, config['actuation']['finger_force']) for i in range(1, 5))
    prior_mass, prior_inertia = model.body_mass.copy(), model.body_inertia.copy()
    configure_plant(model, data, robots, plant)
    # Fixed/known dynamics in the regressor must match the configured plant.
    # Only chassis and seven arm links are estimated online; wheel, hand and
    # actuator-armature terms are known terms and therefore copy after setup.
    nominal = copy.copy(model)
    for robot in robots:
        chassis = np.flatnonzero((nominal.body_weldid == robot.body) & (nominal.body_mass > 0.))
        unknown = np.r_[chassis, [nominal.body(robot.tag + f'panda_link{i}').id for i in range(1, 8)]]
        nominal.body_mass[unknown] = prior_mass[unknown]
        nominal.body_inertia[unknown] = prior_inertia[unknown]
    mj.mj_setConst(nominal, mj.MjData(nominal))
    kinematics = NominalKinematics(nominal)
    regressors = tuple(regressor_factory(nominal, kinematics.data, robot) for robot in robots)
    for robot in robots:
        robot.bind_nominal(kinematics)
    payload = MujocoPayload(model, data)
    initial_state = payload.read_state()
    offsets, rotations = payload.grasp_geometry(initial_state)
    shares = np.asarray(plant['load_fractions'], dtype=float)
    if shares.shape != (4,) or np.any(shares < 0) or not np.isclose(shares.sum(), 1.):
        raise ValueError('Load allocation requires four nonnegative fractions summing to one')
    ctx = PlantContext(model.opt.timestep * sim['control_every_steps'], shares, offsets,
                       rotations, initial_state.rotation)
    return ctx, robots, payload, regressors, initial_state.position

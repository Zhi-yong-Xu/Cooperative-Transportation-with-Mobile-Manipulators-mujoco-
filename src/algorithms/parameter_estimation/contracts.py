"""Joint contracts for plug-ins; shapes, units and timing are documented in READMEs."""
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class Trajectory(Protocol):
    def sample(self, time: float) -> tuple[np.ndarray, np.ndarray]: ...
    def target(self, time: float) -> np.ndarray: ...
    def acceleration(self, time: float) -> np.ndarray: ...


class BasisTrajectory(Trajectory, Protocol):
    """Additional interface for the distributed reference coefficient observer."""
    origin: np.ndarray
    coefficients: np.ndarray
    periodic: bool

    def basis(self, time: float) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass(frozen=True)
class ReferenceSample:
    target: np.ndarray
    poses: np.ndarray
    rates: np.ndarray


class ReferenceObserver(Protocol):
    uses_basis: bool
    uses_acceleration: bool

    def step(self, target, rate, dt, *, basis=None, acceleration=None) -> ReferenceSample: ...


@dataclass(frozen=True)
class CooperativeFrame:
    time: float
    reference: ReferenceSample
    grasp_offsets: np.ndarray
    contact_com: np.ndarray
    resultant: np.ndarray
    internal: np.ndarray
    inferred_object_poses: np.ndarray | None = None
    measured_grasp_twists: np.ndarray | None = None
    measured_base_poses: np.ndarray | None = None


@dataclass(frozen=True)
class CooperativeCommand:
    offset: np.ndarray
    rate: np.ndarray
    wrench_com: np.ndarray
    twist_at_grasp: np.ndarray


class CooperativePolicy(Protocol):
    def step(self, frame: CooperativeFrame) -> CooperativeCommand: ...


@dataclass(frozen=True)
class RobotFeedback:
    position: np.ndarray
    rotation: np.ndarray
    base_position: np.ndarray
    heading: float
    jacobian: np.ndarray
    velocity: np.ndarray
    joints: np.ndarray
    wheel_slip: np.ndarray
    F_ie_W: np.ndarray  # robot on payload, world axes, moment about the EE site


@dataclass(frozen=True)
class PayloadState:
    position: np.ndarray  # world position of the payload body origin
    rotation: np.ndarray
    p_com_W: np.ndarray
    a_com_minus_g_W: np.ndarray | None
    grasp_positions: np.ndarray
    grasp_rotations: np.ndarray


@dataclass(frozen=True)
class ActuationReport:
    saturated: np.ndarray  # four wheel and seven arm motor flags
    wheel_torque: np.ndarray  # four wheel commands actually written


@dataclass(frozen=True)
class ControlDiagnostics:
    inferred_object_poses: np.ndarray
    inferred_object_rotations: np.ndarray
    position_offsets: np.ndarray | None = None
    position_rates: np.ndarray | None = None
    task_wrench_com: np.ndarray | None = None
    parameter_scales: np.ndarray | None = None
    robust_gain: np.ndarray | None = None
    base_xy_error: np.ndarray | None = None
    base_yaw_error: np.ndarray | None = None
    sigma: np.ndarray | None = None
    identification: list | None = None

"""Motor limit switch for paper simulations (not a hardware interface)."""


def disable_motor_limits(model, actuators):
    """Turn off MuJoCo's command, actuator-force and joint actuator-force limits."""
    model.actuator_ctrllimited[actuators] = False
    model.actuator_forcelimited[actuators] = False
    model.jnt_actfrclimited[model.actuator_trnid[actuators, 0]] = False

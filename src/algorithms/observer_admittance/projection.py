"""Mathematical helpers, not actuator conditioning."""
import numpy as np


def project_rate(value, rate, upper, lower=None):
    """Project continuous parameter rates onto their configured interval."""
    projected = np.where((value >= upper) & (rate > 0.), 0., rate)
    if lower is not None:
        projected = np.where((value <= lower) & (projected < 0.), 0., projected)
    return projected

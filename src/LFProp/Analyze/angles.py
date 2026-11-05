"""Principal-angle representations without perturbing canonical inputs."""

from math import pi
from numbers import Real

import numpy as np
import torch


def _wrap(angle, half_period):
    if isinstance(angle, Real):
        if -half_period <= angle < half_period:
            return angle
        return (angle + half_period) % (2.0 * half_period) - half_period
    canonical = (angle >= -half_period) & (angle < half_period)
    wrapped = (angle + half_period) % (2.0 * half_period) - half_period
    if isinstance(angle, torch.Tensor):
        return torch.where(canonical, angle, wrapped)
    return np.where(canonical, angle, wrapped)


def wrap_radians(angle):
    """Represent an orientation in [-pi, pi); preserve in-range input bits."""
    return _wrap(angle, pi)


def wrap_degrees(angle):
    """Represent an orientation in [-180, 180); preserve in-range input bits."""
    return _wrap(angle, 180.0)

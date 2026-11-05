"""Shared scalar and array induction equations for BEMT solvers."""

import numpy as np


def induction_state(phi, lift, drag, loss, solidity, omega_radius, freestream):
    """Return force coefficients, induction, and disk-relative velocities.

    Momentum transport uses the magnitude of axial velocity. Force signs stay
    in the normal and tangential coefficients, including local reverse flow.
    """
    cosine = np.cos(phi)
    sine = np.sin(phi)
    normal = lift * cosine - drag * sine
    tangential = lift * sine + drag * cosine
    denominator = 4.0 * loss * np.abs(sine) * cosine
    axial_term = solidity * normal / denominator
    tangential_term = solidity * tangential / denominator
    induced = omega_radius * axial_term / (1.0 + tangential_term)
    tangential_induction = tangential_term / (1.0 + tangential_term)
    axial_velocity = freestream + induced
    tangential_velocity = omega_radius * (1.0 - tangential_induction)
    return (
        normal,
        tangential,
        induced,
        tangential_induction,
        axial_velocity,
        tangential_velocity,
    )

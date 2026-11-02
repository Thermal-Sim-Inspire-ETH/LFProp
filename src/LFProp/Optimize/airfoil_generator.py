"""Compatibility alias for :mod:`LFProp.Optimize.generative.airfoil_generator`."""

import sys

from .generative import airfoil_generator as _module

sys.modules[__name__] = _module

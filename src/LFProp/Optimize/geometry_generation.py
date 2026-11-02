"""Compatibility alias for :mod:`LFProp.Optimize.generative.geometry_generation`."""

import sys

from .generative import geometry_generation as _module

sys.modules[__name__] = _module

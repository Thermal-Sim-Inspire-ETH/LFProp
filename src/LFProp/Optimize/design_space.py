"""Compatibility alias for :mod:`LFProp.Optimize.generative.design_space`."""

import sys

from .generative import design_space as _module

sys.modules[__name__] = _module

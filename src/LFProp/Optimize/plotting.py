"""Compatibility alias for :mod:`LFProp.Optimize.common.plotting`."""

import sys

from .common import plotting as _module

sys.modules[__name__] = _module

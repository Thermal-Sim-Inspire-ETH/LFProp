"""Compatibility alias for :mod:`LFProp.Optimize.common.problem`."""

import sys

from .common import problem as _module

sys.modules[__name__] = _module

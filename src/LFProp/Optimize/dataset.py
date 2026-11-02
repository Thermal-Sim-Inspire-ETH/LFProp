"""Compatibility alias for :mod:`LFProp.Optimize.common.dataset`."""

import sys

from .common import dataset as _module

sys.modules[__name__] = _module

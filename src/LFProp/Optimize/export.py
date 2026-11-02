"""Compatibility alias for :mod:`LFProp.Optimize.common.export`."""

import sys

from .common import export as _module

sys.modules[__name__] = _module

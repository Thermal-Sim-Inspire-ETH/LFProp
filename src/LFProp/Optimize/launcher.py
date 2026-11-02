"""Compatibility alias for :mod:`LFProp.Optimize.common.launcher`."""

import sys

from .common import launcher as _module

sys.modules[__name__] = _module

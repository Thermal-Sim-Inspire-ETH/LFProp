"""Compatibility alias for :mod:`LFProp.Optimize.common.cli`."""

import sys

from .common import cli as _module

sys.modules[__name__] = _module

if __name__ == "__main__":
    _module.main()

"""The repository's Matplotlib style, shared by library and example plots."""

from typing import Any

import matplotlib as mpl
from cycler import cycler
from matplotlib import style


def apply_plot_style(**overrides: Any) -> tuple:
    """Apply SciencePlots (no LaTeX), 12 pt text and the Set1 color cycle.

    The SciencePlots styles are skipped when that optional package is missing.
    ``overrides`` are extra rcParams. Returns the Set1 colors.
    """
    try:
        import scienceplots  # noqa: F401 - registers the Matplotlib styles
    except ImportError:
        pass
    else:
        style.use(["science", "no-latex"])
    colors = mpl.colormaps["Set1"].colors
    mpl.rcParams.update(
        {"font.size": 12, "axes.prop_cycle": cycler(color=colors), **overrides}
    )
    return colors

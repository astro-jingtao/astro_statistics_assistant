"""Plotting subpackage of asa.

This __init__ re-exports on purpose: it is the public API of the plotting
layer, and users, the examples, the tests and the packaged skill import the
plot functions and their helpers from `asa.plot_methods`. Only public API
lives here; internal building blocks (ColorCycler, the per-function color
cycles `trend_color_cycle` / `scatter_color_cycle`) stay in their defining
modules.
"""

from asa.plot_methods.ax_magic import (
    ax_fill_between,
    ax_fill_betweenx,
    plot_line,
    plot_log_line,
)
from asa.plot_methods.plot_1var import plot_hist
from asa.plot_methods.plot_map import imshow
from asa.plot_methods.plot_methods import (
    plot_confusion_matrix,
    plot_contour,
    plot_corner,
    plot_errorbar,
    plot_heatmap,
    plot_sample_to_point,
    plot_scatter,
    plot_trend,
    plot_volcano,
)
from asa.plot_methods.plot_utils import (
    FixedJitter,
    GaussianJitter,
    Jitter,
    UniformJitter,
    get_color_cycle,
    get_subplots,
    jitter_data,
    resolve_cmap,
    split_ax,
    xy2ij_imshow,
)

__all__ = [
    "FixedJitter",
    "GaussianJitter",
    "Jitter",
    "UniformJitter",
    "ax_fill_between",
    "ax_fill_betweenx",
    "get_color_cycle",
    "get_subplots",
    "imshow",
    "jitter_data",
    "plot_confusion_matrix",
    "plot_contour",
    "plot_corner",
    "plot_errorbar",
    "plot_heatmap",
    "plot_hist",
    "plot_line",
    "plot_log_line",
    "plot_sample_to_point",
    "plot_scatter",
    "plot_trend",
    "plot_volcano",
    "resolve_cmap",
    "split_ax",
    "xy2ij_imshow",
]

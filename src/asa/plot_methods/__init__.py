"""Plotting subpackage of asa; exposes the plotting functions defined in the plot_methods, ax_magic, plot_1var, and plot_map modules."""

from asa.plot_methods.ax_magic import (
    ax_fill_between,
    ax_fill_betweenx,
    plot_line,
    plot_log_line,
)
from asa.plot_methods.plot_1var import plot_hist
from asa.plot_methods.plot_map import imshow
from asa.plot_methods.plot_methods import (
    ColorCycler,
    jitter_data,
    loess_2d_map,
    plot_confusion_matrix,
    plot_contour,
    plot_corner,
    plot_errorbar,
    plot_heatmap,
    plot_sample_to_point,
    plot_scatter,
    plot_trend,
    plot_volcano,
    prepare_data,
    scatter_color_cycle,
    trend_color_cycle,
)

__all__ = [
    'ColorCycler',
    'ax_fill_between',
    'ax_fill_betweenx',
    'jitter_data',
    'loess_2d_map',
    'plot_confusion_matrix',
    'plot_contour',
    'plot_corner',
    'plot_errorbar',
    'plot_heatmap',
    'plot_hist',
    'imshow',
    'plot_line',
    'plot_log_line',
    'plot_sample_to_point',
    'plot_scatter',
    'plot_trend',
    'plot_volcano',
    'prepare_data',
    'scatter_color_cycle',
    'trend_color_cycle',
]

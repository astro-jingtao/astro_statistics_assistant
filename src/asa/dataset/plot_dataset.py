"""Plotting facade on top of BasicDataset.

PlotDataset binds the plot functions of asa.plot_methods to dataset column
names: it resolves names (including '{op}@{name}' transforms and subsample
strings) to numpy arrays, applies subsamples, sets default axis labels,
titles and ranges from the dataset metadata, and broadcasts plots over
x_names x y_names grids. Public entry points are trend, scatter, heatmap,
contour, sample_to_point and corner.
"""

from __future__ import annotations

from collections.abc import Callable
import itertools
from typing import Any

from matplotlib.axes import Axes
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np

from asa.dataset.basic_dataset import BasicDataset
from asa.plot_methods import (
    plot_contour,
    plot_corner,
    plot_heatmap,
    plot_sample_to_point,
    plot_scatter,
    plot_trend,
)
from asa.utils import all_subsample, flag_bad, string_to_list


def _set_text(setter: Callable[..., Any], value: Any, default: Any) -> None:
    """Apply the per-axes text convention: False skips the property, None
    uses the default, anything else is set as given."""
    if value is False:
        return
    setter(default if value is None else value)


def _set_lim(setter: Callable[..., Any], value: Any, default: Any) -> None:
    """Apply the per-axes limit convention: False skips the property, None
    uses the default (a None default, i.e. no declared range, leaves the
    limit untouched), anything else is set as given."""
    if value is False:
        return
    lim = default if value is None else value
    if lim is not None:
        setter(lim)


def _split_each_kwargs(kwargs: dict[str, Any], *, to_2d: bool = False) -> tuple[dict, dict]:
    """Split panel kwargs into the ones shared by all panels and the
    '{key}_each' ones (key -> one value per panel); with to_2d a flat
    per-panel list is promoted to a 2D one (a list whose first entry is a
    list is taken as already 2D)."""
    same_key: dict[str, Any] = {}
    each_key: dict[str, Any] = {}
    for key, value in kwargs.items():
        if key.endswith("_each"):
            each_key[key[:-5]] = value
        else:
            same_key[key] = value
    if to_2d:
        # Note that this code can not solve all problems
        # Corner case: range = [[1, 2], [1, 2]]
        # No plan to deal with such corner case
        # If anyone has a good idea, please let me know
        for key, value in each_key.items():
            if not isinstance(value[0], list):
                each_key[key] = [value]
    return same_key, each_key


def _panel_axes(
    axes: Any, shape: tuple[int, ...], subplots_kwargs: dict[str, Any]
) -> tuple[Figure, np.ndarray]:
    """Return (fig, axes) for a panel grid of the given shape: panels are
    created with auto_subplots when axes is None, otherwise the provided
    Axes (a single one becomes a one-element array) are used and the figure
    is the one they belong to."""
    if axes is None:
        # shape is (n,) or (n1, n2): the grid dimensions of auto_subplots
        n1 = shape[0]
        n2 = shape[1] if len(shape) > 1 else None
        return auto_subplots(n1, n2, **subplots_kwargs)
    if not hasattr(axes, "__iter__"):
        axes = np.array([axes])
    fig = axes.flatten()[0].get_figure()
    return fig, axes


def _scatter_shape(n_x: int, n_y: int) -> str:
    """Layout of an x_names x y_names grid: 'xy' when both vary, 'x' or 'y'
    when only one does, 'single' for one panel."""
    if n_x > 1 and n_y > 1:
        return "xy"
    if n_x > 1:
        return "x"
    if n_y > 1:
        return "y"
    return "single"


def _panel_kwargs(
    same_key: dict[str, Any],
    each_key: dict[str, Any],
    scatter_type: str,
    i: int,
    j: int,
) -> dict[str, Any]:
    """Kwargs of grid panel (i = row, j = column): the shared kwargs plus
    each per-panel entry indexed [i][j] in the full grid, [0][j] when only
    x varies (or for a single panel), [0][i] when only y varies."""
    this_kwargs = same_key.copy()
    for key, value in each_key.items():
        if scatter_type == "xy":
            this_kwargs[key] = value[i][j]
        elif scatter_type in ("x", "single"):
            this_kwargs[key] = value[0][j]
        else:
            this_kwargs[key] = value[0][i]
    return this_kwargs


class PlotDataset(BasicDataset):
    """BasicDataset with name-based plotting built on asa.plot_methods.

    The public facades (trend, scatter, heatmap, contour, sample_to_point,
    corner) resolve column names to numpy arrays and hand them to the
    matching plot_* function, then apply default axis properties from the
    dataset metadata. All values passed to the plot functions should be
    numpy arrays, not Series.
    """

    # -- Note -- that all values passed to plot_xxx should be numpy array, not series

    # TODO: histogram
    # TODO: control 1D/2D

    def __init__(
        self,
        data: Any,
        names: list[str] | None = None,
        labels: dict | list | None = None,
        *,
        ranges: dict | list | None = None,
        unit_labels: dict | list | None = None,
        units: dict | list | None = None,
        snr_postfix: str = "snr",
        err_postfix: str = "err",
    ) -> None:
        """Initialize like BasicDataset and register the method_mapping used
        by plot_xygeneral / plot_xygeneral_no_broadcast (kind string ->
        private plot implementation)."""

        super().__init__(
            data,
            names=names,
            labels=labels,
            ranges=ranges,
            unit_labels=unit_labels,
            units=units,
            snr_postfix=snr_postfix,
            err_postfix=err_postfix,
        )

        self.method_mapping: dict[str, Callable] = {
            "trend": self._trend,
            "contour": self._contour,
            "scatter": self._scatter,
            "heatmap": self._heatmap,
            "sample_to_point": self._sample_to_point,
        }

    def _pop_weights(self, kwargs: dict[str, Any], subsample: np.ndarray) -> np.ndarray | None:
        """Pop 'weights' from kwargs (shared by the private plot methods): a
        str is resolved as a column name, the result is subsampled, None
        stays None."""
        weights = kwargs.pop("weights", None)
        if isinstance(weights, str):
            weights = self.get_data_by_name(weights)
        return None if weights is None else weights[subsample]

    def _trend(
        self,
        x_name: str,
        y_name: str,
        ax: Axes,
        *,
        subsample: str | np.ndarray | None = None,
        xlabel: str | bool | None = None,
        ylabel: str | bool | None = None,
        title: str | bool | None = None,
        xlim: list | bool | None = None,
        ylim: list | bool | None = None,
        legend_kwargs: dict | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Plot a trend line of y_name versus x_name on ax.

        subsample: None, str or ndarray
            Samples to plot (see get_subsample); None plots all samples.

        xlabel, ylabel, title, xlim, ylim:
            Per-axes options; see _set_ax_properties for the None / False /
            string / list conventions.

        legend_kwargs: dict or None
            Passed to ax.legend() when a 'label' was given inside
            errorbar_kwargs, fbetween_kwargs or plot_kwargs.

        weights: str or array-like or None
            Sample weights; a str is resolved as a column name.

        **kwargs are forwarded to plot_methods.plot_trend.
        """

        x = self.get_data_by_name(x_name)
        y = self.get_data_by_name(y_name)
        _subsample = self.get_subsample(subsample)
        _weights = self._pop_weights(kwargs, _subsample)
        plot_trend(x[_subsample], y[_subsample], ax=ax, weights=_weights, **kwargs)
        self._set_ax_properties(
            ax, x_name, y_name, xlabel=xlabel, ylabel=ylabel, title=title, xlim=xlim, ylim=ylim
        )

        for arg_key in ["errorbar_kwargs", "fbetween_kwargs", "plot_kwargs"]:
            if arg_key in kwargs and "label" in kwargs[arg_key]:
                if legend_kwargs is None:
                    legend_kwargs = {}
                ax.legend(**legend_kwargs)
                break

    def _heatmap(
        self,
        x_name: str,
        y_name: str,
        ax: Axes,
        *,
        z_name: str | None = None,
        subsample: str | np.ndarray | None = None,
        xlabel: str | bool | None = None,
        ylabel: str | bool | None = None,
        title: str | bool | None = None,
        xlim: list | bool | None = None,
        ylim: list | bool | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Plot a heatmap of z_name over the (x_name, y_name) plane on ax.

        z_name: str or None
            Column used as z. If None, z = ones, i.e. the heatmap shows the
            sample density (a message is printed) and no default title is
            derived.

        subsample: None, str or ndarray
            Samples to plot (see get_subsample); None plots all samples.

        xlabel, ylabel, title, xlim, ylim:
            Per-axes options; see _set_ax_properties. A None title defaults
            to the label of z_name (when z_name is given).

        weights: str or array-like or None
            Sample weights; a str is resolved as a column name.

        **kwargs are forwarded to plot_methods.plot_heatmap.
        """

        x = self.get_data_by_name(x_name)
        y = self.get_data_by_name(y_name)

        if z_name is None:
            z = np.ones_like(x)
            print("z_name is not specified, use z = np.ones_like(x)")
            print("I think you'd like to specify z_name")
        else:
            z = self.get_data_by_name(z_name)

        _subsample = self.get_subsample(subsample)
        _weights = self._pop_weights(kwargs, _subsample)
        plot_heatmap(x[_subsample], y[_subsample], z[_subsample], ax=ax, weights=_weights, **kwargs)

        if title is None:
            # z_name can be None (z = ones); no label to derive then
            title = None if z_name is None else self.get_label_by_name(z_name)

        self._set_ax_properties(
            ax, x_name, y_name, xlabel=xlabel, ylabel=ylabel, title=title, xlim=xlim, ylim=ylim
        )

    def _contour(
        self,
        x_name: str,
        y_name: str,
        ax: Axes,
        *,
        subsample: str | np.ndarray | None = None,
        xlabel: str | bool | None = None,
        ylabel: str | bool | None = None,
        title: str | bool | None = None,
        xlim: list | bool | None = None,
        ylim: list | bool | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Plot a contour (density) map of (x_name, y_name) on ax.

        When no 'range' kwarg is given, the plot range defaults to
        _get_default_range (the declared ranges, falling back to the
        finite data extrema).

        subsample: None, str or ndarray
            Samples to plot (see get_subsample); None plots all samples.

        xlabel, ylabel, title, xlim, ylim:
            Per-axes options; see _set_ax_properties for the None / False /
            string / list conventions.

        weights: str or array-like or None
            Sample weights; a str is resolved as a column name.

        **kwargs are forwarded to plot_methods.plot_contour.
        """

        x = self.get_data_by_name(x_name)
        y = self.get_data_by_name(y_name)

        _subsample = self.get_subsample(subsample)
        _weights = self._pop_weights(kwargs, _subsample)

        if "range" not in kwargs:
            kwargs["range"] = self._get_default_range(x_name, y_name)

        plot_contour(x[_subsample], y[_subsample], ax=ax, weights=_weights, **kwargs)

        self._set_ax_properties(
            ax, x_name, y_name, xlabel=xlabel, ylabel=ylabel, title=title, xlim=xlim, ylim=ylim
        )

    def _get_default_range(self, x_name: str, y_name: str) -> list:
        """Return the default plot range [[x_min, x_max], [y_min, y_max]] for
        two names: the declared range when set, otherwise the extrema of the
        finite (non-bad) values."""
        xrange = self.get_range_by_name(x_name)
        if xrange is None:
            x = self.get_data_by_name(x_name)
            x = x[~flag_bad(x)]
            xrange = [x.min(), x.max()]
        yrange = self.get_range_by_name(y_name)
        if yrange is None:
            y = self.get_data_by_name(y_name)
            y = y[~flag_bad(y)]
            yrange = [y.min(), y.max()]
        return [xrange, yrange]

    # TODO: set font size
    def _set_ax_properties(
        self,
        ax: Axes,
        x_name: str,
        y_name: str,
        *,
        xlabel: Any,
        ylabel: Any,
        title: Any,
        xlim: Any,
        ylim: Any,
    ) -> None:
        """
        Apply default title, axis labels and limits to a plotted axes.

        For each of xlabel, ylabel, xlim and ylim:
            False: explicitly skip setting the property
            None: fall back to the dataset metadata (the column label, or
                the declared range; a missing range leaves the limit
                untouched)
            any other value: passed to the corresponding ax.set_* method

        title treats None and False alike (both leave the title unset).
        """
        if (title is not False) and (title is not None):
            ax.set_title(title)

        _set_text(ax.set_xlabel, xlabel, self.get_label_by_name(x_name))
        _set_text(ax.set_ylabel, ylabel, self.get_label_by_name(y_name))
        _set_lim(ax.set_xlim, xlim, self.get_range_by_name(x_name))
        _set_lim(ax.set_ylim, ylim, self.get_range_by_name(y_name))

    def _scatter(
        self,
        x_name: str,
        y_name: str,
        ax: Axes,
        *,
        z_name: str | None = None,
        xerr_name: str | list[str] | None = None,
        yerr_name: str | list[str] | None = None,
        subsample: str | np.ndarray | None = None,
        xlabel: str | bool | None = None,
        ylabel: str | bool | None = None,
        title: str | bool | None = None,
        xlim: list | bool | None = None,
        ylim: list | bool | None = None,
        legend_kwargs: dict | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Plot a scatter of y_name versus x_name on ax.

        z_name: str or None
            Column used to color the points, if any.

        xerr_name, yerr_name: str or list of str or None
            Uncertainty column(s) drawn as error bars; a list of names gives
            one array per name (e.g. separate lower and upper errors).

        subsample: None, str or ndarray
            Samples to plot (see get_subsample); None plots all samples.

        xlabel, ylabel, title, xlim, ylim:
            Per-axes options; see _set_ax_properties for the None / False /
            string / list conventions.

        legend_kwargs: dict or None
            Passed to ax.legend() when a 'label' kwarg was given.

        weights: str or array-like or None
            Sample weights; a str is resolved as a column name.

        **kwargs are forwarded to plot_methods.plot_scatter.
        """

        def get_err_by_name(name: str | list[str] | None) -> np.ndarray | list | None:
            """Resolve an error spec (None | name | list of names) to data arrays."""
            if name is None:
                return None
            if isinstance(name, (list, tuple)):
                return list(self.get_data_by_names(name).T)
            return self.get_data_by_name(name)

        def get_err_subsample(
            err: np.ndarray | list | None, subsample: np.ndarray
        ) -> np.ndarray | list | None:
            """Apply a subsample to an error spec resolved by get_err_by_name."""
            if err is None:
                return None
            if isinstance(err, (list, tuple)):
                return [e[subsample] for e in err]
            return err[subsample]

        x = self.get_data_by_name(x_name)
        y = self.get_data_by_name(y_name)
        _z = None if (z_name is None) else self.get_data_by_name(z_name)

        _xerr: Any = get_err_by_name(xerr_name)
        _yerr: Any = get_err_by_name(yerr_name)

        _subsample = self.get_subsample(subsample)
        _weights = self._pop_weights(kwargs, _subsample)

        _x: Any
        _y: Any
        _x, _y, _z = all_subsample([x, y, _z], _subsample)

        _xerr = get_err_subsample(_xerr, _subsample)
        _yerr = get_err_subsample(_yerr, _subsample)

        plot_scatter(_x, _y, z=_z, xerr=_xerr, yerr=_yerr, ax=ax, weights=_weights, **kwargs)
        self._set_ax_properties(
            ax, x_name, y_name, xlabel=xlabel, ylabel=ylabel, title=title, xlim=xlim, ylim=ylim
        )
        if kwargs.get("label") is not None:
            if legend_kwargs is None:
                legend_kwargs = {}
            ax.legend(**legend_kwargs)

    def _sample_to_point(
        self,
        x_name: str,
        y_name: str,
        ax: Axes,
        *,
        subsample: str | np.ndarray | None = None,
        xlabel: str | bool | None = None,
        ylabel: str | bool | None = None,
        title: str | bool | None = None,
        xlim: list | bool | None = None,
        ylim: list | bool | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Plot y_name versus x_name as connected sample-to-point paths on ax.

        subsample: None, str or ndarray
            Samples to plot (see get_subsample); None plots all samples.

        xlabel, ylabel, title, xlim, ylim:
            Per-axes options; see _set_ax_properties for the None / False /
            string / list conventions.

        weights: str or array-like or None
            Sample weights; a str is resolved as a column name.

        **kwargs are forwarded to plot_methods.plot_sample_to_point.
        """
        x = self.get_data_by_name(x_name)
        y = self.get_data_by_name(y_name)

        _subsample = self.get_subsample(subsample)
        _weights = self._pop_weights(kwargs, _subsample)
        plot_sample_to_point(x[_subsample], y[_subsample], ax=ax, weights=_weights, **kwargs)

        self._set_ax_properties(
            ax, x_name, y_name, xlabel=xlabel, ylabel=ylabel, title=title, xlim=xlim, ylim=ylim
        )

    def plot_xygeneral_no_broadcast(
        self,
        kind: str,
        x_names: str | list[str],
        y_names: str | list[str],
        *,
        axes: Any = None,
        subplots_kwargs: dict | None = None,
        **kwargs: Any,
    ) -> tuple[Figure, np.ndarray]:
        """
        Plot one panel per (x_names[i], y_names[i]) pair, without
        broadcasting.

        kind: str
            Key of method_mapping selecting the plot implementation
            ('trend', 'contour', 'scatter', 'heatmap', 'sample_to_point').

        x_names, y_names: str or list of str
            Paired column names; both must have the same length.

        axes: matplotlib Axes or array of Axes or None
            Panels to plot into; new panels are created with auto_subplots
            when None.

        subplots_kwargs: dict or None
            Forwarded to auto_subplots when axes are created.

        Kwargs not ending in '_each' are shared by all panels; a
        '{key}_each' value is a list with one entry per panel, passed as
        'key' to panel i.

        Returns (fig, axes).
        """

        # TODO: return all extra returns by each method

        x_names = string_to_list(x_names)
        y_names = string_to_list(y_names)

        if len(x_names) != len(y_names):
            raise ValueError("x_names and y_names have different length")

        subplots_kwargs = {} if subplots_kwargs is None else subplots_kwargs
        fig, axes = _panel_axes(axes, (len(x_names),), subplots_kwargs)

        same_key, each_key = _split_each_kwargs(kwargs)

        for i in range(len(x_names)):
            this_kwargs = same_key.copy()
            for key in each_key:
                this_kwargs[key] = each_key[key][i]
            self.method_mapping[kind](x_names[i], y_names[i], axes.flat[i], **this_kwargs)

        return fig, axes

    def plot_xygeneral(
        self,
        kind: str,
        x_names: str | list[str],
        y_names: str | list[str],
        *,
        axes: Any = None,
        subplots_kwargs: dict | None = None,
        **kwargs: Any,
    ) -> tuple[Figure, np.ndarray]:
        """
        Plot the x_names x y_names grid, one panel per combination.

        kind: str
            Key of method_mapping selecting the plot implementation.

        x_names, y_names: str or list of str
            Column names; x varies along the columns of the grid and y
            along its rows (panel (i, j) plots x_names[j] vs y_names[i]).

        axes: matplotlib Axes or array of Axes or None
            Panels to plot into, consumed in row-major order; a grid is
            created with auto_subplots when None (n1 x n2 panels for the
            full grid, otherwise n1 * n2 panels in a square-ish grid).

        subplots_kwargs: dict or None
            Forwarded to auto_subplots when axes are created.

        Kwargs not ending in '_each' are shared by all panels; a
        '{key}_each' value is indexed per panel: [i][j] in the full-grid
        case, [0][j] when only x_names varies, [0][i] when only y_names
        varies. A flat list is promoted to 2D (so a list whose first entry
        is itself a list is treated as already 2D).

        Returns (fig, axes).
        """

        # TODO: bin by the third variable
        # TODO: return all extra returns by each method

        x_names = string_to_list(x_names)
        y_names = string_to_list(y_names)
        n1 = len(x_names)
        n2 = len(y_names)
        scatter_type = _scatter_shape(n1, n2)

        subplots_kwargs = {} if subplots_kwargs is None else subplots_kwargs
        shape = (n1, n2) if scatter_type == "xy" else (n1 * n2,)
        fig, axes = _panel_axes(axes, shape, subplots_kwargs)

        same_key, each_key = _split_each_kwargs(kwargs, to_2d=True)

        # i, vertical, y; j, horizontal, x
        for (i, j), ax in zip(itertools.product(range(n2), range(n1)), axes.flatten()):
            this_kwargs = _panel_kwargs(same_key, each_key, scatter_type, i, j)
            self.method_mapping[kind](x_names[j], y_names[i], ax, **this_kwargs)

        return fig, axes

    def _plot_facade(
        self,
        kind: str,
        x_names: str | list[str],
        y_names: str | list[str],
        *,
        broadcast: bool,
        axes: Axes | np.ndarray | None,
        subplots_kwargs: dict | None,
        **kwargs: Any,
    ) -> tuple[Figure, np.ndarray]:
        """Broadcast (plot_xygeneral) or pair (plot_xygeneral_no_broadcast)
        the panels of kind over x_names and y_names; the body shared by the
        public facades."""
        if broadcast:
            return self.plot_xygeneral(
                kind, x_names, y_names, axes=axes, subplots_kwargs=subplots_kwargs, **kwargs
            )
        return self.plot_xygeneral_no_broadcast(
            kind, x_names, y_names, axes=axes, subplots_kwargs=subplots_kwargs, **kwargs
        )

    def trend(
        self,
        x_names: str | list[str],
        y_names: str | list[str],
        *,
        broadcast: bool = True,
        axes: Axes | np.ndarray | None = None,
        subplots_kwargs: dict | None = None,
        **kwargs: Any,
    ) -> tuple[Figure, np.ndarray]:
        """
        Plot trend panels for the given x/y column names.

        broadcast: bool
            If True, plot all x-by-y combinations (plot_xygeneral).
            If False, plot consecutive (x, y) pairs
            (plot_xygeneral_no_broadcast).

        axes, subplots_kwargs, **kwargs:
            Passed to plot_xygeneral / plot_xygeneral_no_broadcast; kwargs
            reach the underlying plot function (e.g. 'weights', which may
            be a column name).

        Returns (fig, axes).
        """
        return self._plot_facade(
            "trend",
            x_names,
            y_names,
            broadcast=broadcast,
            axes=axes,
            subplots_kwargs=subplots_kwargs,
            **kwargs,
        )

    def contour(
        self,
        x_names: str | list[str],
        y_names: str | list[str],
        *,
        broadcast: bool = True,
        axes: Axes | np.ndarray | None = None,
        subplots_kwargs: dict | None = None,
        **kwargs: Any,
    ) -> tuple[Figure, np.ndarray]:
        """
        Plot contour panels for the given x/y column names.

        Parameters
        ----------
        x_names: str or list of str
            The names of x variables

        y_names: str or list of str
            The names of y variables

        broadcast: bool
            If True, broadcast the plot to all combinations of x and y.
            If False, plot consecutive (x, y) pairs, which requires x_names
            and y_names to have the same length.

        axes: matplotlib.axes.Axes or array of Axes
            The axes to plot on. If None, create new axes

        subplots_kwargs: dict
            The kwargs for auto_subplots

        **kwargs:
            The kwargs for self.plot_xygeneral or self.plot_xygeneral_no_broadcast

        Returns
        -------
        fig, axes
            The figure and the axes array holding the panels.
        """
        return self._plot_facade(
            "contour",
            x_names,
            y_names,
            broadcast=broadcast,
            axes=axes,
            subplots_kwargs=subplots_kwargs,
            **kwargs,
        )

    def corner(
        self,
        names: str | list[str] | np.ndarray | None = None,
        *,
        axes: Any = None,
        **kwargs: Any,
    ) -> Any:
        """
        Plot a corner plot of the given columns.

        names: str or list of str or None
            Columns to include; all columns when None.

        axes: array of Axes or None
            Existing axes to draw into (converted with np.atleast_1d); a new
            figure is created when None.

        The 'labels' kwarg defaults to the dataset display labels of names
        unless explicitly given.

        Returns the object returned by plot_methods.plot_corner, which
        receives the data as an (n_samples, n_names) array.
        """
        if names is None:
            names = self.names

        if "labels" not in kwargs:
            kwargs["labels"] = [self.get_label_by_name(name) for name in names]

        if axes is not None:
            axes = np.atleast_1d(axes)
            fig = axes.flatten()[0].get_figure()
        else:
            fig = None

        xs = np.array([self.get_data_by_name(name) for name in names]).T
        return plot_corner(xs, fig=fig, **kwargs)

    def scatter(
        self,
        x_names: str | list[str],
        y_names: str | list[str],
        *,
        broadcast: bool = True,
        axes: Axes | np.ndarray | None = None,
        subplots_kwargs: dict | None = None,
        **kwargs: Any,
    ) -> tuple[Figure, np.ndarray]:
        """
        Plot scatter panels for the given x/y column names.

        broadcast: bool
            If True, plot all x-by-y combinations (plot_xygeneral).
            If False, plot consecutive (x, y) pairs
            (plot_xygeneral_no_broadcast).

        axes, subplots_kwargs, **kwargs:
            Passed to plot_xygeneral / plot_xygeneral_no_broadcast; kwargs
            reach the underlying plot function (e.g. 'z_name', 'xerr_name',
            'yerr_name' and 'weights', which may be a column name).

        Returns (fig, axes).
        """
        return self._plot_facade(
            "scatter",
            x_names,
            y_names,
            broadcast=broadcast,
            axes=axes,
            subplots_kwargs=subplots_kwargs,
            **kwargs,
        )

    def heatmap(
        self,
        x_names: str | list[str],
        y_names: str | list[str],
        *,
        broadcast: bool = True,
        axes: Axes | np.ndarray | None = None,
        subplots_kwargs: dict | None = None,
        **kwargs: Any,
    ) -> tuple[Figure, np.ndarray]:
        """
        Plot heatmap panels for the given x/y column names.

        broadcast: bool
            If True, plot all x-by-y combinations (plot_xygeneral).
            If False, plot consecutive (x, y) pairs
            (plot_xygeneral_no_broadcast).

        axes, subplots_kwargs, **kwargs:
            Passed to plot_xygeneral / plot_xygeneral_no_broadcast; kwargs
            reach the underlying plot function (e.g. 'z_name' and
            'weights', which may be a column name).

        Returns (fig, axes).
        """
        return self._plot_facade(
            "heatmap",
            x_names,
            y_names,
            broadcast=broadcast,
            axes=axes,
            subplots_kwargs=subplots_kwargs,
            **kwargs,
        )

    def sample_to_point(
        self,
        x_names: str | list[str],
        y_names: str | list[str],
        *,
        broadcast: bool = True,
        axes: Axes | np.ndarray | None = None,
        subplots_kwargs: dict | None = None,
        **kwargs: Any,
    ) -> tuple[Figure, np.ndarray]:
        """
        Plot sample-to-point panels for the given x/y column names.

        broadcast: bool
            If True, plot all x-by-y combinations (plot_xygeneral).
            If False, plot consecutive (x, y) pairs
            (plot_xygeneral_no_broadcast).

        axes, subplots_kwargs, **kwargs:
            Passed to plot_xygeneral / plot_xygeneral_no_broadcast; kwargs
            reach the underlying plot function (e.g. 'weights', which may
            be a column name).

        Returns (fig, axes).
        """
        return self._plot_facade(
            "sample_to_point",
            x_names,
            y_names,
            broadcast=broadcast,
            axes=axes,
            subplots_kwargs=subplots_kwargs,
            **kwargs,
        )


def auto_subplots(
    n1: int,
    n2: int | None = None,
    *,
    figshape: tuple | None = None,
    figsize: tuple | None = None,
    dpi: int = 400,
) -> tuple[Figure, np.ndarray]:
    """
    Create a figure with a grid of axes.

    n1: int
        Number of panels, or of grid columns when n2 is given.

    n2: int or None
        Number of grid rows (vertical); when None, a square grid with
        ceil(sqrt(n1)) rows and columns is created to cover n1 panels.

    figshape: tuple or None
        (rows, columns) of the grid; overrides the automatic shape.

    figsize: tuple or None
        Figure size in inches; defaults to 4 inches per panel.

    dpi: int
        Figure dpi (default 400).

    Returns (fig, axes), with axes always an array even for a single panel.
    """
    if figshape is None:
        if n2 is None:
            figshape = (int(np.ceil(np.sqrt(n1))), int(np.ceil(np.sqrt(n1))))
        else:
            figshape = (n2, n1)  # vertical, horizontal
    if figsize is None:
        figsize = (figshape[1] * 4, figshape[0] * 4)
    fig, axes = plt.subplots(figshape[0], figshape[1], figsize=figsize, dpi=dpi)
    if not hasattr(axes, "__iter__"):
        axes = np.array([axes])
    return fig, axes

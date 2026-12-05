"""Plotting utilities: subplot grids, axis splitting, per-axes color cycling, and jitter strategies."""

from __future__ import annotations

from typing import Any, cast

from matplotlib import gridspec
import matplotlib.axes
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np


def xy2ij_imshow(
    x: np.ndarray,
    y: np.ndarray,
    img_shape: tuple[int, int],
    extent: tuple[float, float, float, float],
    origin: str,
) -> tuple[int, int]:
    """Convert x, y coordinates to the index of the image.

    Parameters
    ----------
    x : array_like
        The x-coordinate of the points.
    y : array_like
        The y-coordinate of the points.
    img_shape : tuple of int
        The shape of the image.
    extent : tuple of float
        The extent of the image, (xmin, xmax, ymin, ymax).
    origin : str
        The origin of the image, 'upper' or 'lower' as in `imshow`.

    Returns
    -------
    int
        The first index of the image.
    int
        The second index of the image.
    """
    x = np.asarray(x)
    y = np.asarray(y)

    dx = (extent[1] - extent[0]) / img_shape[1]
    dy = (extent[3] - extent[2]) / img_shape[0]

    i = np.floor((y - extent[2]) / dy)
    j = np.floor((x - extent[0]) / dx)

    if origin == "upper":
        i = img_shape[0] - i

    # scalar output; squeeze first to avoid deprecated array -> int casting
    return int(np.squeeze(i)), int(np.squeeze(j))


def _space_list(spaces: float | list[float] | None, n_gaps: int) -> list[float]:
    """Per-gap spacing from one value or a per-gap list; 0.2 for every gap by default."""
    if spaces is None:
        return [0.2] * n_gaps
    if isinstance(spaces, (float, int)):
        return [spaces] * n_gaps
    return list(spaces)


def _interleave(panels: list, spaces: list[float]) -> list:
    """GridSpec ratios with a spacer after every panel except the last."""
    ratios: list = []
    for panel, space in zip(panels[:-1], spaces):
        ratios += [panel, space]
    return [*ratios, panels[-1]]


def get_subplots(
    nrows: int,
    ncols: int,
    *,
    squeeze: bool = True,
    left: float | None = None,
    right: float | None = None,
    bottom: float | None = None,
    top: float | None = None,
    wspaces: float | list[float] | None = None,
    hspaces: float | list[float] | None = None,
    height_ratios: list | None = None,
    width_ratios: list | None = None,
    **fig_kwargs,
) -> tuple[matplotlib.figure.Figure, np.ndarray]:
    """
    Create a figure and a grid of subplots with per-gap spacing control.

    Unlike `plt.subplots`, the spacing between adjacent columns (rows) can be
    given as one value per gap, implemented by interleaving spacer columns
    (rows) in the underlying GridSpec.

    Parameters
    ----------
    nrows : int
        Number of subplot rows.
    ncols : int
        Number of subplot columns.
    squeeze : bool, optional
        If True (default), squeeze the returned axes array as `plt.subplots`
        does.
    left : float, optional
        The left figure margin, passed to GridSpec. Default is None.
    right : float, optional
        The right figure margin, passed to GridSpec. Default is None.
    bottom : float, optional
        The bottom figure margin, passed to GridSpec. Default is None.
    top : float, optional
        The top figure margin, passed to GridSpec. Default is None.
    wspaces : float or list, optional
        Width(s) of the gaps between adjacent columns, in the same units as
        `width_ratios`. Default is 0.2 for every gap.
    hspaces : float or list, optional
        Height(s) of the gaps between adjacent rows, in the same units as
        `height_ratios`. Default is 0.2 for every gap.
    height_ratios : list, optional
        Relative heights of the subplot rows. Default is equal heights.
    width_ratios : list, optional
        Relative widths of the subplot columns. Default is equal widths.
    **fig_kwargs : dict
        Additional keyword arguments passed to `plt.figure`.

    Returns
    -------
    matplotlib.figure.Figure
        The created figure.
    numpy.ndarray
        The axes objects; squeezed if `squeeze` is True.
    """
    width_ratios = width_ratios if width_ratios is not None else [1] * ncols
    height_ratios = height_ratios if height_ratios is not None else [1] * nrows

    gs = gridspec.GridSpec(
        nrows * 2 - 1,
        ncols * 2 - 1,
        left=left,
        right=right,
        bottom=bottom,
        top=top,
        wspace=0,
        hspace=0,
        width_ratios=_interleave(width_ratios, _space_list(wspaces, ncols - 1)),
        height_ratios=_interleave(height_ratios, _space_list(hspaces, nrows - 1)),
    )
    fig = plt.figure(**fig_kwargs)

    axes = np.empty((nrows, ncols), dtype=object)
    for i in range(nrows):
        for j in range(ncols):
            axes[i, j] = fig.add_subplot(gs[2 * i, 2 * j])

    return fig, np.squeeze(axes) if squeeze else axes


def split_ax(
    ax: matplotlib.axes.Axes,
    nrows: int,
    ncols: int,
    *,
    ax_off: bool = True,
    wspace: float | None = None,
    hspace: float | None = None,
    height_ratios: list | None = None,
    width_ratios: list | None = None,
) -> np.ndarray:
    """
    Split an existing axes into a grid of new axes occupying its area.

    The new axes are added to the same figure at the position of `ax`; the
    original `ax` stays in place and is turned off if `ax_off` is True.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes to split.
    nrows : int
        Number of rows of the new grid.
    ncols : int
        Number of columns of the new grid.
    ax_off : bool, optional
        If True (default), turn off the original axes after the split.
    wspace : float, optional
        Spacing between the new columns, passed to GridSpecFromSubplotSpec.
        Default is None.
    hspace : float, optional
        Spacing between the new rows, passed to GridSpecFromSubplotSpec.
        Default is None.
    height_ratios : list, optional
        Relative heights of the new rows. Default is None.
    width_ratios : list, optional
        Relative widths of the new columns. Default is None.

    Returns
    -------
    numpy.ndarray
        The new axes, reshaped to (nrows, ncols) and squeezed.
    """
    sub_sub_gridspec = gridspec.GridSpecFromSubplotSpec(
        nrows,
        ncols,
        # cast: get_subplotspec is Optional but None is not a valid spec here
        subplot_spec=cast(gridspec.SubplotSpec, ax.get_subplotspec()),
        wspace=wspace,
        hspace=hspace,
        height_ratios=height_ratios,
        width_ratios=width_ratios,
    )

    axes = [
        ax.figure.add_subplot(sub_sub_gridspec[i, j]) for i in range(nrows) for j in range(ncols)
    ]

    if ax_off:
        ax.axis("off")

    return np.squeeze(np.array(axes).reshape(nrows, ncols))


def get_color_cycle() -> list[str]:
    """Return the colors of the current rcParams color cycle (`axes.prop_cycle`).

    Returns
    -------
    list of str
        The colors, read at call time: the result follows a
        `plt.style.use(...)` or an rcParams change made after the import (an
        import-time constant would not).
    """
    return plt.rcParams["axes.prop_cycle"].by_key()["color"]


class ColorCycler:
    """Hand out the colors of the rcParams color cycle, one after another.

    The position in the cycle is tracked separately for each axes, so
    successive calls for the same axes advance the cycle while other axes
    are unaffected. The cycle itself is read from rcParams on every call
    (see `get_color_cycle`).

    Attributes
    ----------
    record : dict
        The position in the cycle of every axes served so far.
    """

    def __init__(self) -> None:
        """Start with an empty per-axes color-position record."""
        self.record: dict[matplotlib.axes.Axes, int] = {}

    def next(self, ax: matplotlib.axes.Axes | None = None) -> Any:
        """Return the next color for `ax`, advancing that axes' position in the cycle.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            The axes whose position advances; the current axes when None.

        Returns
        -------
        str
            The next color of the rcParams color cycle.
        """
        if ax is None:
            ax = plt.gca()
        if ax not in self.record:
            self.record[ax] = 0
        cycle = get_color_cycle()
        color = cycle[self.record[ax]]
        self.record[ax] = (self.record[ax] + 1) % len(cycle)
        return color


class Jitter:
    """Base class for jitter strategies that displace data points.

    Jittering visually separates discrete or heavily overlapping points;
    subclasses implement `jitter(x)` returning the displaced array.
    """

    def __init__(self) -> None:
        """No state; concrete strategies carry their own parameters."""

    def jitter(self, x: np.ndarray) -> np.ndarray:
        """Placeholder; concrete strategies implement the displacement."""
        raise NotImplementedError("Jitter subclasses must implement jitter(x)")


class GaussianJitter(Jitter):
    """Jitter strategy adding Gaussian noise to each point: x + N(0, scale).

    Parameters
    ----------
    scale : float, optional
        Standard deviation of the Gaussian noise. Default is 0.1.
    random_state : None, int or numpy.random.Generator, optional
        Seed of the noise draws; the global np.random stream is never
        consumed nor seeded. Default is None.

    Attributes
    ----------
    scale : float
        The standard deviation of the noise.
    rng : numpy.random.Generator
        The generator of the noise draws.
    """

    def __init__(
        self, scale: float = 0.1, random_state: int | np.random.Generator | None = None
    ) -> None:
        """Store the noise standard deviation and the draw generator."""
        self.scale = scale
        self.rng = np.random.default_rng(random_state)
        super().__init__()

    def jitter(self, x: np.ndarray) -> np.ndarray:
        """Return x plus Gaussian noise of the stored scale."""
        return x + self.rng.normal(0, self.scale, size=x.size)


class UniformJitter(Jitter):
    """Jitter strategy adding uniform noise to each point: x + U(-scale/2, scale/2).

    Parameters
    ----------
    scale : float, optional
        Total width of the uniform noise interval. Default is 0.1.
    random_state : None, int or numpy.random.Generator, optional
        Seed of the noise draws; the global np.random stream is never
        consumed nor seeded. Default is None.

    Attributes
    ----------
    scale : float
        The total width of the noise interval.
    rng : numpy.random.Generator
        The generator of the noise draws.
    """

    def __init__(
        self, scale: float = 0.1, random_state: int | np.random.Generator | None = None
    ) -> None:
        """Store the total width of the noise interval and the draw generator."""
        self.scale = scale
        self.rng = np.random.default_rng(random_state)
        super().__init__()

    def jitter(self, x: np.ndarray) -> np.ndarray:
        """Return x plus uniform noise over the stored interval."""
        return x + self.rng.uniform(-self.scale / 2, self.scale / 2, size=x.size)


class FixedJitter(Jitter):
    """Jitter strategy shifting all points by the same amount: x + offset.

    Parameters
    ----------
    offset : float, optional
        The constant offset added to every point. Default is 0.1.

    Attributes
    ----------
    offset : float
        The constant shift.
    """

    def __init__(self, offset: float = 0.1) -> None:
        """Store the constant shift."""
        self.offset = offset
        super().__init__()

    def jitter(self, x: np.ndarray) -> np.ndarray:
        """Return x shifted by the stored offset."""
        return x + self.offset


def jitter_data(x: np.ndarray, jitter: Jitter | tuple[str, float] | None) -> np.ndarray:
    """
    Apply jittering to x according to the given strategy.

    Parameters
    ----------
    x : array_like
        The values to jitter.
    jitter : None, Jitter, or tuple
        None returns x unchanged; a Jitter instance is used directly; a tuple
        ('gaussian'|'uniform'|'fixed', param) selects the matching strategy
        with scale/offset = param.

    Returns
    -------
    ndarray
        The jittered values (`x` itself when `jitter` is None).

    Raises
    ------
    ValueError
        If the tuple jitter type is none of 'gaussian', 'uniform', 'fixed'.
    """
    if jitter is None:
        return x
    if isinstance(jitter, tuple):
        if jitter[0] == "gaussian":
            jitter = GaussianJitter(scale=jitter[1])
        elif jitter[0] == "uniform":
            jitter = UniformJitter(scale=jitter[1])
        elif jitter[0] == "fixed":
            jitter = FixedJitter(offset=jitter[1])
        else:
            raise ValueError(f"Invalid jitter type: {jitter[0]}")
    return jitter.jitter(x)


def resolve_cmap(cmap: Any) -> matplotlib.colors.Colormap:
    """Resolve a colormap argument to a Colormap.

    Parameters
    ----------
    cmap : str or matplotlib.colors.Colormap or None
        The name of a colormap, a Colormap, or None for the rcParams default
        colormap (`image.cmap`).

    Returns
    -------
    matplotlib.colors.Colormap
        The named, given or default colormap.
    """
    if cmap is None:
        cmap = plt.rcParams["image.cmap"]
    return plt.colormaps.get_cmap(cmap) if isinstance(cmap, str) else cmap

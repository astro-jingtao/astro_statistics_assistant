"""Plotting utilities: subplot grids, axis splitting, per-axes color cycling, and jitter strategies."""

import functools
from typing import Final

from matplotlib import gridspec
from matplotlib.axes import Axes
import matplotlib.pyplot as plt
import numpy as np

from asa.utils import all_asarray, any_empty, ensure_parameter_spec, is_empty, remove_bad


def xy2ij_imshow(x, y, img_shape, extent, origin):
    """
    Convert x, y coordinates to the index of the image.

    Parameters:
    - x: array-like - The x-coordinate of the points.
    - y: array-like - The y-coordinate of the points.
    - img_shape: array-like - The shape of the image.
    - extent: array-like - The extent of the image.
    - origin: str - The origin of the image.

    Returns:
    - i: array-like - The first index of the image.
    - j: array-like - The second index of the image.

    """
    x = np.asarray(x)
    y = np.asarray(y)

    dx = (extent[1] - extent[0]) / img_shape[1]
    dy = (extent[3] - extent[2]) / img_shape[0]

    i = np.floor((y - extent[2]) / dy)
    j = np.floor((x - extent[0]) / dx)

    if origin == 'upper':
        i = img_shape[0] - i

    # scalar output; squeeze first to avoid deprecated array -> int casting
    return int(np.squeeze(i)), int(np.squeeze(j))


def get_subplots(nrows,
                 ncols,
                 squeeze=True,
                 left=None,
                 right=None,
                 bottom=None,
                 top=None,
                 wspaces=None,
                 hspaces=None,
                 height_ratios=None,
                 width_ratios=None,
                 **fig_kwargs):
    """
    Create a figure and a grid of subplots with per-gap spacing control.

    Unlike `plt.subplots`, the spacing between adjacent columns (rows) can be
    given as one value per gap, implemented by interleaving spacer columns
    (rows) in the underlying GridSpec.

    Parameters:
    - nrows: int - Number of subplot rows.
    - ncols: int - Number of subplot columns.
    - squeeze: bool - If True (default), squeeze the returned axes array as `plt.subplots` does.
    - left, right, bottom, top: float, optional - Figure margins passed to GridSpec.
    - wspaces: float or list, optional - Width(s) of the gaps between adjacent columns, in the same units as `width_ratios`. Default is 0.2 for every gap.
    - hspaces: float or list, optional - Height(s) of the gaps between adjacent rows, in the same units as `height_ratios`. Default is 0.2 for every gap.
    - height_ratios: list, optional - Relative heights of the subplot rows. Default is equal heights.
    - width_ratios: list, optional - Relative widths of the subplot columns. Default is equal widths.
    - **fig_kwargs: dict - Additional keyword arguments passed to `plt.figure`.

    Returns:
    - fig: matplotlib.figure.Figure - The created figure.
    - axes: numpy.ndarray - The axes objects; squeezed if `squeeze` is True.
    """
    if wspaces is None:
        wspaces = [0.2] * (ncols - 1)
    elif isinstance(wspaces, float) or isinstance(wspaces, int):
        wspaces = [wspaces] * (ncols - 1)
    if hspaces is None:
        hspaces = [0.2] * (nrows - 1)
    elif isinstance(hspaces, float) or isinstance(hspaces, int):
        hspaces = [hspaces] * (nrows - 1)

    if width_ratios is None:
        width_ratios = [1] * ncols
    if height_ratios is None:
        height_ratios = [1] * nrows

    gs_width_ratios = []
    for panel, space in zip(width_ratios[:-1], wspaces):
        gs_width_ratios += [panel, space]
    gs_width_ratios.append(width_ratios[-1])

    gs_height_ratios = []
    for panel, space in zip(height_ratios[:-1], hspaces):
        gs_height_ratios += [panel, space]
    gs_height_ratios.append(height_ratios[-1])

    gs = gridspec.GridSpec(nrows * 2 - 1,
                           ncols * 2 - 1,
                           left=left,
                           right=right,
                           bottom=bottom,
                           top=top,
                           wspace=0,
                           hspace=0,
                           width_ratios=gs_width_ratios,
                           height_ratios=gs_height_ratios)
    fig = plt.figure(**fig_kwargs)

    axes = np.empty((nrows, ncols), dtype=object)
    for i in range(nrows):
        for j in range(ncols):
            axes[i, j] = fig.add_subplot(gs[2 * i, 2 * j])

    if squeeze:
        return fig, np.squeeze(axes)
    return fig, axes


def split_ax(ax,
             nrows,
             ncols,
             ax_off=True,
             wspace=None,
             hspace=None,
             height_ratios=None,
             width_ratios=None):
    """
    Split an existing axes into a grid of new axes occupying its area.

    The new axes are added to the same figure at the position of `ax`; the
    original `ax` stays in place and is turned off if `ax_off` is True.

    Parameters:
    - ax: matplotlib.axes.Axes - The axes to split.
    - nrows: int - Number of rows of the new grid.
    - ncols: int - Number of columns of the new grid.
    - ax_off: bool - If True (default), turn off the original axes after the split.
    - wspace: float, optional - Spacing between the new columns, passed to GridSpecFromSubplotSpec.
    - hspace: float, optional - Spacing between the new rows, passed to GridSpecFromSubplotSpec.
    - height_ratios: list, optional - Relative heights of the new rows.
    - width_ratios: list, optional - Relative widths of the new columns.

    Returns:
    - axes: numpy.ndarray - The new axes, reshaped to (nrows, ncols) and squeezed.
    """
    sub_sub_gridspec = gridspec.GridSpecFromSubplotSpec(
        nrows,
        ncols,
        subplot_spec=ax.get_subplotspec(),
        wspace=wspace,
        hspace=hspace,
        height_ratios=height_ratios,
        width_ratios=width_ratios)

    axes = []

    for i in range(nrows):
        for j in range(ncols):
            axes.append(ax.figure.add_subplot(sub_sub_gridspec[i, j]))

    if ax_off:
        ax.axis('off')

    return np.squeeze(np.array(axes).reshape(nrows, ncols))


COLOR_CYCLE: Final = plt.rcParams['axes.prop_cycle'].by_key()['color']


class ColorCycler:
    """
    Hand out the colors of the rcParams color cycle, one after another.

    The position in the cycle is tracked separately for each axes, so
    successive calls for the same axes advance the cycle while other axes
    are unaffected.
    """

    def __init__(self):
        """Start with an empty per-axes color-position record."""
        # self.color_index = 0
        # self.current_ax = None
        self.record = {}

    def next(self, ax=None):
        """
        Return the next color for `ax` (the current axes if None), advancing that axes' position in the cycle.
        """
        if ax is None:
            ax = plt.gca()
        if ax not in self.record:
            self.record[ax] = 0
        color = COLOR_CYCLE[self.record[ax]]
        self.record[ax] = (self.record[ax] + 1) % len(COLOR_CYCLE)
        return color


class Jitter:
    """
    Base class for jitter strategies that displace data points.

    Jittering visually separates discrete or heavily overlapping points;
    subclasses implement `jitter(x)` returning the displaced array.
    """

    def __init__(self):
        """No state; concrete strategies carry their own parameters."""

    def jit(self, x):
        """Empty placeholder; subclasses implement `jitter` instead."""


class GaussianJitter(Jitter):
    """
    Jitter strategy adding Gaussian noise to each point: x + N(0, scale).

    Parameters:
    - scale: float - Standard deviation of the Gaussian noise. Default is 0.1.
    - random_state: None, int or np.random.Generator - seed of the noise
      draws; the global np.random stream is never consumed nor seeded.
    """

    def __init__(self, scale=0.1, random_state=None):
        """Store the noise standard deviation and the draw generator."""
        self.scale = scale
        self.rng = np.random.default_rng(random_state)
        super().__init__()

    def jitter(self, x):
        """Return x plus Gaussian noise of the stored scale."""
        return x + self.rng.normal(0, self.scale, size=x.size)


class UniformJitter(Jitter):
    """
    Jitter strategy adding uniform noise to each point: x + U(-scale/2, scale/2).

    Parameters:
    - scale: float - Total width of the uniform noise interval. Default is 0.1.
    - random_state: None, int or np.random.Generator - seed of the noise
      draws; the global np.random stream is never consumed nor seeded.
    """

    def __init__(self, scale=0.1, random_state=None):
        """Store the total width of the noise interval and the draw generator."""
        self.scale = scale
        self.rng = np.random.default_rng(random_state)
        super().__init__()

    def jitter(self, x):
        """Return x plus uniform noise over the stored interval."""
        return x + self.rng.uniform(
            -self.scale / 2, self.scale / 2, size=x.size)


class FixedJitter(Jitter):
    """
    Jitter strategy shifting all points by the same amount: x + offset.

    Parameters:
    - offset: float - The constant offset added to every point. Default is 0.1.
    """

    def __init__(self, offset=0.1):
        """Store the constant shift."""
        self.offset = offset
        super().__init__()

    def jitter(self, x):
        """Return x shifted by the stored offset."""
        return x + self.offset


def jitter_data(x, jitter):
    """
    Apply jittering to x according to the given strategy.

    Parameters:
    - x: array-like - The values to jitter.
    - jitter: None, Jitter, or tuple - None returns x unchanged; a Jitter instance is used directly; a tuple ('gaussian'|'uniform'|'fixed', param) selects the matching strategy with scale/offset = param.

    Returns:
    - array-like - The jittered values.

    Raises:
    - ValueError: If the tuple jitter type is none of 'gaussian', 'uniform', 'fixed'.
    """
    if jitter is None:
        return x
    if isinstance(jitter, tuple):
        if jitter[0] == 'gaussian':
            jitter = GaussianJitter(scale=jitter[1])
        elif jitter[0] == 'uniform':
            jitter = UniformJitter(scale=jitter[1])
        elif jitter[0] == 'fixed':
            jitter = FixedJitter(offset=jitter[1])
        else:
            raise ValueError(f'Invalid jitter type: {jitter[0]}')
    return jitter.jitter(x)

def prepare_data(*args, arg_names=None, to_transpose=None):
    """
    all_asarray + remove_bad + check empty
    """
    args = all_asarray(args)
    args = remove_bad(args, to_transpose=to_transpose)

    if arg_names is None:
        if any_empty(args):
            raise ValueError('Some data are empty after removing bad values.')
    elif len(arg_names) != len(args):
        raise ValueError(
            f'Number of {arg_names} does not match the number of data.')
    else:
        empty_lst = []
        for arg, name in zip(args, arg_names):
            if (arg is not None) and is_empty(arg):
                empty_lst.append(name)
        if empty_lst:
            raise ValueError(
                f'Some {arg_names} are empty after removing bad values: {empty_lst}.'
            )

    if len(args) == 1:
        args = args[0]

    return args

'''
2D LOESS (locally weighted regression) smoothing of scattered samples and maps.

Modified from the original implementation of Kai Wang (王凯, https://www.kosmoswalker.com/).
'''

import numpy as np
from scipy.spatial import KDTree


class LOESS2D:
    """2D LOESS smoother for scattered (x, y, val) samples.

    The smoothed value at a query point is the weighted average of its
    n_nbr nearest neighbours (found with a KDTree built in normalized
    coordinates), using tricube weights of the normalized distances times
    the per-point weights w. Without boxsize, coordinates are normalized by
    their 17/50/84 quantile spread (an axis with coincident quantiles
    contributes zero distance, with a printed warning unless quiet is
    set); with boxsize the periodic KDTree is used on the raw coordinates
    (x scaled by xy_ratio) and normalization is skipped. See __init__ for
    the parameters.
    """

    def __init__(self,
                 x,
                 y,
                 val,
                 n_nbr,
                 w=None,
                 boxsize=None,
                 xy_ratio=1,
                 verbose=False,
                 quiet=False):
        """
        x, y, val: ndarray with shape (N, )
            input coordinate and values
        n_nbr: number of neighbours for smoothing, or fraction w.r.t. to the total population
            # of neighbors = (n_nbr >= 1) ? int(n_nbr) : int(n_nbr * N)
        w: ndarray with shape (N, )
            weight for each point
        boxsize: optional
            if assigned a value, the distance is calculated in a periodic box;
            coordinates must lie in [0, boxsize) as scipy requires, and in
            this mode quantile normalization is skipped (x is only scaled
            by xy_ratio)
        xy_ratio:
            weight in the calculation of distance
            d = sqrt(xy_ratio * (x_1 - x_2)^2 + (y_1 - y_2)^2)^2
        quiet: bool
            if True, suppress the warning printed for a degenerate
            coordinate axis (q84 == q17)
        """
        # Record the transformation for x and y coordinates
        if boxsize is None:
            self._xnorm = self._gen_norm(x, xy_ratio, 'x', quiet)
            self._ynorm = self._gen_norm(y, axis='y', quiet=quiet)
            tree_boxsize = None
        else:
            # Quantile normalization centers ~half the data at negative
            # values, which a periodic KDTree cannot accept; in a periodic
            # box use the raw coordinates (x scaled by xy_ratio, the box
            # in x scaled the same way) and require them to lie in
            # [0, boxsize) as scipy does.
            self._xnorm = lambda v: v * xy_ratio
            self._ynorm = lambda v: v
            tree_boxsize = np.asarray(boxsize) * np.array([xy_ratio, 1])
        self._xn = self._xnorm(x)
        self._yn = self._ynorm(y)
        self._val = val.copy()
        self._w = np.ones_like(x) if w is None else w.copy()
        self._tree = KDTree(np.column_stack((self._xn, self._yn)),
                            copy_data=True,
                            boxsize=tree_boxsize)
        self._n_nbr = int(n_nbr) if n_nbr >= 1 else int(n_nbr * len(x))
        if self._n_nbr > len(x):
            raise ValueError(
                "Number of smoothing neighbors exceeds the total number of points"
            )
        if verbose:
            print("# of neightbours for smoothing: %d" % self._n_nbr)

    def __call__(self, x, y):
        """
        Evaluate the smoothed value at each query point (x, y).

        The neighbours are looked up in normalized coordinates and their
        values are averaged with tricube weights of the normalized
        distances, further multiplied by the per-point weights w. x and y
        must be 1D arrays of equal length.
        """
        x_norm = self._xnorm(x)
        y_norm = self._ynorm(y)
        d_nbr, i_nbr = self._tree.query(np.column_stack((x_norm, y_norm)),
                                        self._n_nbr)
        d_norm = (d_nbr.T / d_nbr[:, -1]).T
        weight = np.power(1 - np.power(d_norm, 3), 3) * self._w[i_nbr]
        return np.sum(weight * self._val[i_nbr], axis=1) / np.sum(weight,
                                                                  axis=1)

    def _gen_norm(self, arr, ratio=1, axis='', quiet=False):
        """
        Normalize the coordinate using quantiles rather than the standard deviation
        to avoid the impact of outliners.
        """
        xl, x_med, xu = np.quantile(arr, [0.17, 0.5, 0.84])
        if xu == xl:
            # Degenerate coordinate: no spread, the axis contributes no
            # distance (avoids 0/0 -> NaN coordinates for KDTree).
            if not quiet:
                print(f'Warning: the {axis} coordinate is degenerate '
                      '(q84 == q17); it contributes zero distance to the '
                      'neighbor search')
            return lambda x: np.zeros_like(np.asarray(x, dtype=float))
        return lambda x: (x - x_med) / (xu - xl) * ratio


def loess_smooth(Z, W=None, n_nbr=0.5, mask=None):
    '''Smooth a 2D map by LOESS over the pixels selected by mask.

    The pixels where mask is True (default: all) provide the sample
    coordinates (their row and column indices), values Z and weights W of
    the LOESS2D fit, which is then evaluated at every pixel of the map,
    returning an array with the shape of Z.
    '''

    if W is None:
        W = np.ones_like(Z)
    if mask is None:
        mask = np.ones_like(Z, dtype=bool)

    xx, yy = np.meshgrid(np.arange(Z.shape[1]), np.arange(Z.shape[0]))

    return loess_2d_map(xx[mask],
                        yy[mask],
                        Z[mask],
                        xx,
                        yy,
                        w=W[mask],
                        n_nbr=n_nbr)


def loess_2d_map(x, y, z, xnew, ynew, w=None, n_nbr=0.5):
    '''It takes the x, y, and z values of the original data, the xnew and ynew values of the new position, and the
    number of neighbors to use in the LOESS fit, and returns the z values of the new grid
    
    Parameters
    ----------
    x
        the x-coordinates of the data points
    y
        the y-coordinates of the data points
    z
        the data to be smoothed
    xnew
        the x-coordinates of the points at which to interpolate
    ynew
        The y-coordinates of the points at which to interpolate
    w
        The weight for each data point. If None, all points are weighted equally.
    n_nbr
        The number of neighbors to use for the LOESS fit.
        number of neighbors = (n_nbr >= 1) ? int(n_nbr) : int(n_nbr * N)
    
    Returns
    -------
        the value at (xnew, ynew)
    
    '''
    shape = xnew.shape
    x_flat_new = xnew.flatten()
    y_flat_new = ynew.flatten()
    loess = LOESS2D(x, y, z, n_nbr, w=w)
    zout_flat = loess(x_flat_new, y_flat_new)
    return zout_flat.reshape(shape)

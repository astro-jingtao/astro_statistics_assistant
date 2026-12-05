# Plotting

Two surfaces, same styling rules: array-level functions in
`asa.plot_methods`, and `PlotDataset` facades that resolve names,
units, labels, ranges, and subsamples, then call the array level with
sensible axis defaults. When a `Dataset` is in hand, prefer the facade.

## Array level (`asa.plot_methods`)

| Function | What it draws |
| -------- | ------------- |
| `plot_trend(x, y, bins=20, ...)` | binned trend: per-bin statistic with error bars and fill-between interval |
| `plot_scatter(x, y, z=..., ...)` | scatter with optional color-coding, KDE coloring, LOESS smoothing, error bars |
| `plot_heatmap(x, y, z, ...)` | 2D binned heatmap (pcolor or contour rendering) |
| `plot_contour(x, y, ...)` | density plot: data points, density colormap and contours enclosing mass fractions (`levels=`: a number of Gaussian sigma contours or the fractions themselves); the density is a histogram, a KDE (`kde_smooth=True`) or a smoothed histogram (`smooth=`) from `asa.binning_methods.density_2d` |
| `plot_corner(xs, ...)` | corner plot: a 1-D histogram per dimension on the diagonal, the 2-D `plot_contour` density of every pair below it |
| `plot_errorbar(x, y, ...)` | error-bar plot with the shared styling |
| `plot_sample_to_point(x, y, ...)` | per-point markers for sampled pairs |
| `plot_volcano(x_lst, y, method='pearsonr', ...)` | volcano plot of association scores against a response |
| `plot_confusion_matrix(y_true, y_pred, ...)` | confusion-matrix heatmap: counts or a normalized view, optional conditionals, lift and class frequencies |

All accept `ax=` (default `plt.gca()`), `range=`/`auto_p=` for limits,
and `weights=`. The `range` argument follows the package pattern:
`None` (data min/max), `'auto'` (percentile-based), a `[min, max]`
pair, or per-dimension lists — normalized by `auto_set_range`.

Module-level color cycles (`trend_color_cycle`,
`scatter_color_cycle`, instances of `ColorCycler`) auto-advance series
colors per axes. `get_color_cycle()` returns the colors of matplotlib's
current `axes.prop_cycle` (read at call time, so it follows
`plt.style.use`).

## Helpers (`asa.plot_methods.plot_utils`, `ax_magic`)

- `get_subplots(nrows, ...)` — figure/grid creation with package
  defaults.
- `split_ax(ax, ...)` — split an axis for twin/stacked panels.
- `Jitter` family (`GaussianJitter`, `UniformJitter`, `FixedJitter`)
  + `jitter_data` — displace overlapping/discrete points before
  scatter.
- `ax_fill_between` / `ax_fill_betweenx` — interval fills;
  `plot_line` / `plot_log_line` — reference lines, log-scaling
  variants.
- `plot_1var.plot_hist` — 1D histogram with package styling.
- `plot_map.imshow` — image display with masking and percentile
  clipping (`pmin`/`pmax`).

## Dataset facades (`PlotDataset`)

`ds.trend / ds.scatter / ds.heatmap / ds.contour / ds.corner /
ds.sample_to_point(x_names, y_names, ...)` — broadcast over name
lists (pass `broadcast=False` to pair them elementwise instead),
create a square subplot grid sized to the panel count, and apply the
dataset's labels/units/ranges as axis defaults. Any of the default
axis properties can be overridden (`xlabel='...'`,
`ylabel=False` to clear, `title=`, `xlim=`, `ylim=`).
`ds.heatmap` takes `z_name=None` to plot pure density (z = 1).
`plot_xygeneral` is the generic broadcast engine underneath.

## Corner plots (`asa.plot_methods.plot_corner`)

`plot_corner(xs, ...)` (or `ds.corner(names, ...)`) draws the
projections of an `(n_samples, n_dim)` sample (a 1-D array is one
dimension): a 1-D histogram per dimension on the diagonal and the 2-D
density of every pair (`plot_contour`: data points, density colormap,
contours) below it. Options: `weights=`, `truths=` (markers plus
reference lines), `quantiles=` (dashed lines; the values are logged at
INFO), `show_titles=` with `title_fmt=`, `labels=`, `range=` (None: the
data extent; `'auto'`: the 1-99 % range; or per dimension a `[min, max]`
pair or a scalar fraction for the equal-tailed (weighted) range),
per-dimension `bins=` / `hist_bin_factor=`, `kde_smooth` / `smooth`
(2-D panels) and `kde_smooth1d` / `smooth1d` (1-D), `reverse=`,
`max_n_ticks=`, `top_ticks=`, `use_math_text=`, `scale_hist=`, and the
`plot_contour` keywords (`levels=`, `fill_contours=`,
`plot_datapoints=`, ...) for the panels. Pass a figure made by
`plot_corner` back as `fig=` to overplot a second sample of the same
dimensions (its layout is reset to the corner margins); `plot_add=` /
`plot_add_1d=` hooks draw extra content on each panel. Messages go to
the logger `asa.plot_methods.plot_methods`: a column without dynamic
range gets the default range of +/- 0.5 around its value with a warning
(the former `Bcorner.corner` raised). `quiet` / `verbose` are gone
(logging) and `extents` is `range`.

## Confusion matrix (`asa.plot_methods.plot_confusion_matrix`)

`plot_confusion_matrix(y_true, y_pred, *, labels=None, display_labels=None,
normalize=None, show_counts=True, show_conditionals=False, show_lift=False,
show_marginals=False, cmap="Blues", vmin=None, vmax=None, colorbar=True,
xlabel="predicted", ylabel="true", title=None, ax=None)` draws the
confusion matrix as a heatmap: rows are `y_true`, columns are `y_pred`.
Each cell shows the raw count, or with `normalize=` the normalized value
(`'true'`: every row, the recall P(pred | true); `'pred'`: every column,
the precision P(true | pred); `'all'`: the joint probability) plus the
raw count in parentheses unless `show_counts=False`. `labels=` is the
class label set in the order of the matrix (sklearn's `confusion_matrix`
`labels`: a class that never occurs keeps a zero row and column); the
default is the sorted unique labels. `display_labels=` names the classes
on the ticks (one per class; the default is the labels themselves, so
integer classes read 0, 1, ...). `show_conditionals=True` adds the two
conditional probabilities of every cell as small texts below the cell
value (bottom left P(true | pred), bottom right P(pred | true)),
`show_lift` the lift P(true, pred) / (P(true) P(pred)), `show_marginals`
the class frequencies on the tick labels. `vmin` / `vmax` fix the color
range (default `[0, max]` of the displayed values), `colorbar=False`
skips the colorbar, `xlabel` / `ylabel` / `title` are the axis texts
(None leaves a label untouched). The cell text is white on dark cells
and black on light ones. The figure is the caller's: create it with
`get_subplots` and pass `ax=` (the former `figsize` parameter is gone).
Two classifiers against each other (`y_true` = method A, `y_pred` =
method B, with `normalize="all"`, `show_conditionals`, `show_lift`,
`show_marginals`) is the agreement view.

## Testing plots

In test suites, set the Agg backend (`matplotlib.use("Agg")`) and
close figures in a fixture; every plot function here is backend-neutral.

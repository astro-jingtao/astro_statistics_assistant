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
| `plot_errorbar(x, y, ...)` | error-bar plot with the shared styling |
| `plot_sample_to_point(x, y, ...)` | per-point markers for sampled pairs |
| `plot_volcano(x_lst, y, method='pearsonr', ...)` | volcano plot of association scores against a response |
| `plot_confusion_matrix(y_A, y_B, ...)` | classified-vs-true confusion matrix |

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

## Corner plots (`asa.Bcorner`, vendored)

`asa.Bcorner.corner(xs, ...)` — corner/pair plot for posterior-style
samples: 1D hists + 2D density contours, weights, truths, quantile
markers, KDE or gaussian smoothing, `reverse` layout. Reach it through
`plot_corner` or `ds.corner` for package styling. `Bcorner.quantile`
is a weighted-quantile helper used for the contour levels.

Vendored code — behavior follows upstream; do not expect asa-wide
conventions inside (see [pitfalls.md](pitfalls.md) for the known 1D +
`fig=` limitation).

## Testing plots

In test suites, set the Agg backend (`matplotlib.use("Agg")`) and
close figures in a fixture; every plot function here is backend-neutral.

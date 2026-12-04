# Dataset Layer (`asa.dataset`)

Class chain: `BasicDataset` (data + metadata + name resolution) →
`PlotDataset` (plotting facades) → `Dataset` (ML facades). Every
capability below is reachable on a `Dataset`; on a `BasicDataset`
everything except the ML/plot facades applies.

## Construction

`BasicDataset(data, names, ...)` wraps a pandas DataFrame shape and
keeps four metadata dicts keyed by plain column name:

| Attribute | Content |
| --------- | ------- |
| `.labels` | display labels (used as default axis titles) |
| `.unit_labels` | unit strings for labels (win over `.units` when both set) |
| `.units` | astropy `u.Unit` per column (enforced on unit-carrying writes; without a `unit_labels` entry the unit is rendered as inline LaTeX for labels) |
| `.ranges` | default `[min, max]` per column (applied to plot axes) |

Update them through `update_labels` / `update_unit_labels` /
`update_names` / `update_ranges` / `update_units`, not by hand.

## Column-name expressions

Names passed to any `*_by_name` method are expressions:

| Name | Resolves to |
| ---- | ----------- |
| `x` | the column itself |
| `x_err` | the error column if present; otherwise derived |
| `x_snr` | signal-to-noise ratio derived from `x` and `x_err` |
| `log10@x`, `square@x` | operation applied on read (`OP_MAP`); label rendering goes through `OP_MAP_LABEL` |

`get_range_by_name` follows the same expressions: a range registered
for `x` applies to `log10@x` requests unless the expression name has
its own entry.

## Subsampling — `get_subsample(sub)`

`sub` may be:

- `None` — all rows;
- a bool ndarray (length = number of rows);
- an int ndarray of row indices;
- a string:
  - a boolean column name registered in the dataset;
  - an inequality expression over columns, e.g.
    `"x > 3 & (y < 2 | z == 1)"` — each referenced name resolves
    through `get_data_by_name`, so `_err`/`_snr`/`@op` expressions work
    inside inequalities too; combine with `&`, `|`, `~`.

Index helpers: `index_to_bool_subsample`, `string_to_subsample`,
`inequality_to_subsample` (the parser lives in
`asa.dataset.inequality_utlis`).

## Rows and columns

- `add_row(rows)` — append; a flat list `[v1, v2, ...]` is one row
  (normalized internally with `np.atleast_2d`).
- `add_col(new_cols, new_names)` — append columns; an astropy `Quantity`
  column under a declared name is converted to that unit, and under a
  new undeclared name its unit is registered in `.units` automatically.
  A list of Quantity scalars is never merged into a common unit: under
  a declared name every element is converted to it, and under a new
  undeclared name all elements must carry the same unit as written
  (otherwise ValueError) — `kg` and `1000 g` count as two units. Multi-name Quantity arrays are rejected — pass a list of
  single columns instead.
- `ds['name'] = value` — a new name routes through `add_col`; an
  existing name converts a `Quantity` (or a list of Quantity scalars)
  to its declared unit (ValueError when undeclared).
  `ds[['a', 'b']] = value2d` applies the same two rules per column.
- `del_col(key)` / `del_row(key)` — by name(s) or index.

## Errors and labels

- `get_err_by_name(name)` — the error array for a column (follows the
  `x_err` convention).
- `get_label_by_name(name, with_unit=True)` — display label, unit
  appended; the plot facades use this for default axis titles.
- `get_data_by_names` / `get_labels_by_names` — list variants.
- `remove_snr_postfix` / `remove_err_postfix` — map a derived name back
  to its base column name.

## ML facades (`Dataset`)

| Method | What it does |
| ------ | ------------ |
| `get_RF_importance(x_names, y_name, ...)` | random-forest feature importance (Gini or permutation) |
| `get_RF_importance_bootstrap(...)` | the same under bootstrap resampling; returns stacked arrays |
| `get_LDA_projection(x_names, y_name, ...)` | LDA projection of the features |
| `search_combination_OLS(...)` / `search_combination_RF(...)` | exhaustive feature-subset search (OLS / RF, regression or classification) |

All facades accept `subsample=` (any form above), `bad_treatment=`
(`'drop'` or `'ignore'`), and `problem_type=` (`'classification'` /
`'regression'`, guessed from `y` when `None`). Return shapes follow the
underlying array-level functions in `asa.correlation_methods` /
`asa.feature_selection_methods` / `asa.projection_methods` — see
[ml.md](ml.md).

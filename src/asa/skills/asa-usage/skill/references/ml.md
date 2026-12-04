# ML & Feature Selection

## Random-forest importance (`asa.correlation_methods.get_RF_importance`)

Array-level entry point (the `Dataset` facade adds subsampling and
name plumbing): `get_RF_importance(x, y, problem_type,
importance_type='gini', test_size=0.2, return_more=False,
add_random=False, n_random=1, RF_kwargs=None, random_state=None)`. With
`return_more=True` you also get scores, the fitted forest, and the
train/test splits. `add_random=True` stacks permuted-y columns onto x
— a real feature must beat them to matter.

`random_state` (None, int, or `np.random.Generator`) seeds every draw
of the call — the permutations, the train/test split, the forest, and
the permutation importances — so one value makes the whole call
reproducible; the global `np.random` stream is never consumed. The
same parameter exists on the Dataset facades (`get_RF_importance`,
`get_RF_importance_bootstrap`, `search_combination_RF`) and on
`random_subsample`; bootstrap rounds all draw from one shared
generator, so one seed reproduces the full bootstrap.

`get_RF_importance_bootstrap` (Dataset facade) repeats the fit under
bootstrap resampling and stacks the per-run results into arrays.

## Exhaustive feature-subset search (`asa.feature_selection_methods`)

`search_combination_OLS(features, y, ...)` and
`search_combination_RF_cls` / `search_combination_RF_reg` evaluate all
feature subsets and rank them (CV-scored; `CVBest` records the best
configuration, `get_metric` resolves the scoring name). Feasible for
small feature counts (2^n subsets) — this is a selection audit, not a
high-dimensional method.

## Projections (`asa.projection_methods`)

`get_LDA_projection` / `lda_loop(X, y, n_loop=2)` — LDA projection and
repeated-projection loops for class separation.

## sklearn wrappers (`asa.sklearn_tools`)

| Tool | Use |
| ---- | --- |
| `preprocessing.PCA_QT_Transformer` | per-layer quantile-transform + PCA pipeline (`PCA_QT_Layer` is the single-layer building block) |
| `preprocessing.SphericalCoordinatesTransformer` / `spherical_coordinates_trans(x, k)` | project Cartesian data onto spherical harmonics / angular coordinates; `jacobian(r, angles)` returns the per-sample Jacobian of the spherical-to-Cartesian map |
| `mixture.GaussianMixture` / `new_GMM` | sklearn GMM wrapper with astronomy-friendly defaults and a factory |
| `auto_tune.get_RF_CVS(...)` | grid/randomized cross-validated RF hyperparameter search |

## Class balancing & type checks (`asa.utils`)

- `balance_class(x, y, random_state=None)` — random undersampling of
  majority classes before classification fits; `random_state` feeds a
  private generator (it does not seed the global `np.random` stream).
- `is_int` / `is_float` / `is_bool` / `is_real_number` (`asa.utils`) — type
  checks used to guess problem types and validate columns. `kind=None`
  (default) accepts a single value or an array-like; `kind='scalar'` only a
  single value, `kind='array-like'` only an array-like (anything
  `np.asarray` reads: list, tuple, ndarray, pandas/jax arrays), judged by
  its values. A bool is neither an int nor a real number.
- `guess_problem_type(y)` (in `asa.dataset`) applies the same logic to
  pick `'classification'` vs `'regression'`.

# Changelog

All notable changes to this skill are documented here.
Format follows [keep-a-changelog](https://keepachangelog.com/);

## 2026-12-03

### Changed

- Optional parameters are keyword-only across the package: functions
  with more than five parameters keep only their data arguments
  positional (new hard rule R5 and a pitfalls entry). Calls that passed
  optional arguments positionally now raise TypeError.
- The `get_RF_importance` return-shape entry was stale: both importance
  types return a plain ndarray; the permutation Bunch is only the
  trailing `return_more` element.
- A list of Quantity scalars added under a new, undeclared name is no
  longer merged into a common unit by astropy: all elements must carry
  the same unit (that unit is registered), otherwise ValueError. Under
  a declared name every element is converted to that unit. The same
  rules now apply to a sequence of Quantity scalars assigned to an
  existing column.

## 2026-11-09

### Changed

- Skills root moved from the repository root (`skills/`) into the
  importable package (`asa/skills/`): an installable package ships its
  skills with the distribution, so consumers reach them from the
  installed package, not from a checkout-only directory. The deployment
  guide moved with the root and is now `asa/skills/SKILL-DEPLOY.md`
  (formerly the container's `deploy_guide.md`), rewritten for the
  installed-package consumer; `python -m asa.skills` prints the skills
  directory. `package_data` in `setup.py` carries the tree in
  distributions. Skill content unchanged.

## 2026-10-09

### Added

- Initial skill: retrieval-map SKILL.md with module map and hard rules.
- `references/dataset.md` — construction, name expressions, subsample
  strings, rows/columns, ML facades.
- `references/regression.md` — estimator selection table, result-dict
  reading, error formatting, uncertainty propagation.
- `references/statistics.md` — binning, weighted/robust stats,
  correlation/MI, matching, shrinkage, outliers, LOESS, emcee, saver.
- `references/ml.md` — RF importance, feature-subset search, LDA,
  sklearn wrappers.
- `references/plotting.md` — array-level functions, plot utils,
  dataset facades, vendored corner plots.
- `references/pitfalls.md` — verified sharp edges.
- `meta.yaml` + `deploy_guide.md` beside the skill container.

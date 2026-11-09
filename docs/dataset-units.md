# Astropy Units in the Dataset

This document describes how `asa` datasets (`BasicDataset` and its subclasses `PlotDataset` / `Dataset`) handle astropy units: where physical units live, where values are converted, and where unit information is deliberately dropped.

## The mental model: numbers in the table, units in the metadata

A dataset stores its samples in `self.data`, a pandas DataFrame, and **every cell of that DataFrame is a plain number**. A column never holds an `astropy.units.Quantity`. Physical units are metadata: `self.units` is a dict mapping column name to an astropy unit (`u.Unit`), declared when the dataset is built or later with `update_units({'name': unit})`. A column whose name is absent from `self.units` has no declared unit.

Conversions between units happen at exactly two boundaries — on the way in (`add_col`, and `__setitem__` on an existing column) and on the way out (`get_data_by_name(..., with_unit=True)`). Everything in between (statistics, regression, ML, plotting) sees plain numpy numbers.

```mermaid
flowchart LR
    Q["astropy Quantity\n(values + unit)"] -->|"add_col:\nconvert .to(declared unit),\nstore .value"| D["self.data\nplain numbers"]
    Q -->|"__setitem__, existing name:\nconvert .to(declared unit),\nstore .value"| D
    N["plain array / scalar"] -->|"add_col:\nstored as is"| D
    D -->|"get_data_by_name(name,\nwith_unit=True):\nvalues * declared unit"| Q2["Quantity out"]
    D -->|"get_data_by_name(name)\n[default]"| P["plain ndarray out"]
    M["self.units\n{name: u.Unit}"] -.declares the unit.-> D
    M -.looked up at both ends.- Q
```

Two adjacent metadata channels are easy to confuse with `self.units`:

- `self.unit_labels` (`{name: str}`) holds **display strings** appended to axis labels and titles by `get_label_by_name`. Setting `unit_labels={'x': 'kpc (comoving)'}` declares no physical unit. For display purposes an explicit `unit_labels` entry always wins; without one, `get_label_by_name` falls back to the column's declared astropy unit rendered as inline LaTeX (`u.km / u.s` becomes `$\mathrm{km\,s^{-1}}$`), so declaring `units={'x': u.kpc}` does surface in plot labels after all. A dimensionless declared unit appends nothing.
- `self.ranges` holds plot ranges as plain numbers in whatever unit the data are stored; no unit conversion is applied to them anywhere.

## Ingest: `add_col` converts Quantities to the declared unit

`add_col(new_cols, new_names)` accepts an `astropy.units.Quantity`, but only under rules that keep the table unit-homogeneous:

1. A Quantity can be added as a **single column** (`new_names` of length 1), or inside a list/tuple of columns added one name at a time. A 2D Quantity array spanning several columns is rejected.
2. The target column's unit **must already be declared** in `self.units`. A Quantity whose unit is convertible (`u.Unit.is_equivalent`) is converted with `.to(declared unit)` and only the numeric `.value` is stored. A Quantity added for an undeclared name raises a `ValueError` asking for the unit to be declared first — this is the mechanism that prevents a "kilogram column" from silently living under a "solar mass" name.
3. Plain arrays and scalars are stored without any inspection: the caller is responsible for supplying values already expressed in the declared unit.

Example: with `units={'mass': u.Msun}` declared, `add_col(u.Quantity([1e33, 2e33], u.kg), 'mass')` stores `[502.9, 1005.8]` — kilograms converted to solar masses at the door.

## Egress: `get_data_by_name` can reattach the unit

`get_data_by_name(name, with_unit=True)` multiplies the stored numbers by the column's unit, returning a Quantity:

- A **declared** column returns a proper `Quantity` carrying the declared unit.
- An **undeclared** column returns a plain ndarray: `get_unit_by_name` falls back to the integer `1`, and multiplying numbers by `1` is a no-op. `with_unit=True` therefore never fails, but it only produces a Quantity where a unit was declared.
- **Derived names ignore `with_unit` entirely**: `'{op}@{name}'` transformed columns (e.g. `log10@mass`), signal-to-noise names (`'{name}_snr'`) and uncertainty names (`'{name}_err'`) always return plain numbers, because a nonlinear function of a quantity (or a ratio like SNR) does not carry the original unit.

The default `with_unit=False` returns plain numbers — this is what the entire plotting layer and all statistical / regression / ML methods consume.

## Assignment: `__setitem__` follows the ingest rules on existing columns

`ds['mass'] = value` behaves the same way whether the name exists or not:

- A **new** name is routed through `add_col`, so assigning a Quantity to a new column follows the ingest rules above (conversion if declared, `ValueError` if not).
- An **existing** column written with a Quantity follows the same rule: with `units={'mass': u.Msun}` declared, `ds['mass'] = u.Quantity(v, u.kg)` stores the values **converted to solar masses**; a Quantity for an undeclared name raises `ValueError`. Plain arrays and scalars are stored without inspection, like in `add_col`.

Constructing a dataset from a DataFrame that holds Quantity columns likewise stores numbers without any declared-unit involvement; declare units and convert explicitly if cross-unit data are involved.

## What the units channel does not do

- **No unit propagation through computation.** Regression, statistics, feature selection and plotting all receive plain arrays; results carry no units.
- **No unit arithmetic in labels.** Axis labels and titles come from `self.labels` plus a unit string resolved as: an explicit `unit_labels` entry, else the declared astropy unit rendered as inline LaTeX, else nothing. No conversion or cancellation ever happens on the display string.
- **No validation on plain-array input.** Nothing stops a plain array in the wrong unit from being stored under a declared name; the declared unit is a conversion reference, not a guard on every write.

## Quick reference

| Operation | Unit behavior |
| --- | --- |
| `Dataset(..., units={...})` / `update_units({name: unit})` | Declares units; metadata only, no data change |
| `add_col(Quantity, name)` with declared unit | Converts to declared unit, stores plain values |
| `add_col(Quantity, name)` without declared unit | `ValueError` (declare the unit first) |
| `add_col(plain array, name)` | Stored as is, unit not checked |
| `ds[name] = Quantity`, new name | Routed through `add_col` (same rules) |
| `ds[name] = Quantity`, existing name | Converted to the declared unit; `ValueError` if undeclared |
| `get_data_by_name(name, with_unit=True)`, declared | Returns `Quantity` in the declared unit |
| `get_data_by_name(name, with_unit=True)`, undeclared | Returns plain ndarray |
| `get_data_by_name('log10@name' / '..._snr' / '..._err', with_unit=True)` | Plain ndarray; `with_unit` ignored |
| Plotting (`trend`, `heatmap`, `corner`, ...) | Plain data; unit string = `unit_labels` entry, else declared `units` unit as inline LaTeX, else none |

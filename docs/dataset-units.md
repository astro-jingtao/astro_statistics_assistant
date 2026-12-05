# Astropy Units in the Dataset

This document describes how `asa` datasets (`BasicDataset` and its subclasses `PlotDataset` / `Dataset`) handle astropy units: where physical units live, where values are converted, and where unit information is deliberately dropped.

## The mental model: numbers in the table, units in the metadata

A dataset stores its samples in `self.data`, a pandas DataFrame, and **every cell of that DataFrame is a plain number**. A column never holds an `astropy.units.Quantity`. Physical units are metadata: `self.units` is a dict mapping column name to an astropy unit (`u.Unit`), declared when the dataset is built or later with `update_units({'name': unit})`. A column whose name is absent from `self.units` has no declared unit.

Conversions between units happen at exactly two boundaries — on the way in (`add_col`, and `__setitem__` on an existing column) and on the way out (`get_data_by_name(..., with_unit=True)`). Everything in between (statistics, regression, ML, plotting) sees plain numpy numbers.

```mermaid
flowchart LR
    Q["astropy Quantity\n(values + unit)"] -->|"add_col, new name:\nregister unit,\nstore .value"| D["self.data\nplain numbers"]
    Q -->|"add_col / __setitem__,\ndeclared unit:\nconvert .to(declared unit),\nstore .value"| D
    N["plain array / scalar"] -->|"add_col:\nstored as is"| D
    D -->|"get_data_by_name(name,\nwith_unit=True):\nvalues * declared unit"| Q2["Quantity out"]
    D -->|"get_data_by_name(name)\n[default]"| P["plain ndarray out"]
    M["self.units\n{name: u.Unit}"] -.declares the unit.-> D
    M -.written on add,\nlooked up at both ends.- Q
```

Two adjacent metadata channels are easy to confuse with `self.units`:

- `self.unit_labels` (`{name: str}`) holds **display strings** appended to axis labels and titles by `get_label_by_name`. Setting `unit_labels={'x': 'kpc (comoving)'}` declares no physical unit. For display purposes an explicit `unit_labels` entry always wins; without one, `get_label_by_name` falls back to the column's declared astropy unit rendered as inline LaTeX (`u.km / u.s` becomes `$\mathrm{km\,s^{-1}}$`), so declaring `units={'x': u.kpc}` does surface in plot labels after all. A dimensionless declared unit appends nothing.
- `self.ranges` holds plot ranges as plain numbers in whatever unit the data are stored; no unit conversion is applied to them anywhere.

## Ingest: `add_col` converts Quantities to the declared unit, or registers it

`add_col(new_cols, new_names)` accepts an `astropy.units.Quantity`, but only under rules that keep the table unit-homogeneous. The rule table has two questions — does the target name already have a declared unit, and is the input one Quantity or a sequence of Quantity scalars:

| Target name | Input | Result |
| --- | --- | --- |
| declared unit | Quantity | converted to the declared unit, plain values stored |
| declared unit | sequence of Quantity scalars | every element converted to the declared unit (an element the unit cannot absorb raises `ValueError`) |
| new, undeclared | Quantity | the Quantity's unit is registered, plain values stored |
| new, undeclared | sequence of Quantity scalars | all elements must carry **the same unit, as written** (compared by hash: `kg` and `1000 g` are different units): that unit is registered; a mix raises `ValueError` |

1. A Quantity can be added as a **single column** (`new_names` of length 1), or inside a list/tuple of columns added one name at a time. A 2D Quantity array spanning several columns is rejected.
2. If the target column's unit is **already declared** in `self.units`, a Quantity whose unit is convertible (`u.Unit.is_equivalent`) is converted with `.to(declared unit)` and only the numeric `.value` is stored.
3. If the target name is **new and undeclared**, the Quantity's own unit is **registered** in `self.units` for that name and the values are stored — `ds['mass'] = u.Quantity(v, u.kg)` on a fresh name gives a column declared in kg. The declared unit can still be changed afterwards with `update_units`.
4. A sequence (list, tuple, or object ndarray) of Quantity scalars is **never merged into a common unit**: without a declared unit, `[1 * u.kg, 2000 * u.g]` raises `ValueError` instead of silently becoming kg or g — convert the elements to one unit first (or declare the unit of the name); with a declared unit every element is converted to it. Units are compared as written (astropy hashes the unit's scale), so `kg` and `1000 g` count as two different units although `u.kg == 1000 * u.g`; the same written form built twice (`u.km / u.s` and `u.Unit("km/s")`) is one unit.
5. Plain arrays and scalars are stored without any inspection: the caller is responsible for supplying values already expressed in the declared unit.

Example: with `units={'mass': u.Msun}` declared, `add_col(u.Quantity([1e33, 2e33], u.kg), 'mass')` stores `[502.9, 1005.8]` — kilograms converted to solar masses at the door. Without any declaration, `add_col(u.Quantity([1e33, 2e33], u.kg), 'mass')` stores `[1e33, 2e33]` and registers `units['mass'] = u.kg`.

## Egress: `get_data_by_name` can reattach the unit

`get_data_by_name(name, with_unit=True)` multiplies the stored numbers by the column's unit, returning a Quantity:

- A **declared** column returns a proper `Quantity` carrying the declared unit.
- An **undeclared** column returns a plain ndarray: `get_unit_by_name` falls back to the integer `1`, and multiplying numbers by `1` is a no-op. `with_unit=True` therefore never fails, but it only produces a Quantity where a unit was declared.
- **Derived names ignore `with_unit` entirely**: `'{op}@{name}'` transformed columns (e.g. `log10@mass`), signal-to-noise names (`'{name}_snr'`) and uncertainty names (`'{name}_err'`) always return plain numbers, because a nonlinear function of a quantity (or a ratio like SNR) does not carry the original unit.

The default `with_unit=False` returns plain numbers — this is what the entire plotting layer and all statistical / regression / ML methods consume.

## Assignment: `__setitem__` routes through the two canonical column entries

Column assignment has exactly two canonical paths, and every entry point uses them: **adding a new column** (`add_col`, the rules above) and **updating an existing column** (`_update_col` internally). `ds['mass'] = value`:

- A **new** name is routed through `add_col`, so assigning a Quantity to a new column registers its unit (or converts, when declared).
- An **existing** column written with a Quantity converts to the declared unit: with `units={'mass': u.Msun}` declared, `ds['mass'] = u.Quantity(v, u.kg)` stores the values **converted to solar masses**; a Quantity for an undeclared name raises `ValueError` (the update path cannot invent a unit for data already living under that name). A sequence of Quantity scalars (`[1 * u.kg, 2 * u.kg]`, or an object ndarray of them) follows the same rule: converted element by element to the declared unit, or rejected when the name is undeclared. Plain arrays and scalars replace the column without inspection, like in `add_col`: the column takes the dtype of the value (a bool mask stays bool).
- A **list-of-str key** (`ds[['a', 'b']] = value2d`) sends each existing name through the update path and each new name through `add_col`, column by column.

## Construction: DataFrames holding Quantity columns

`pd.DataFrame({'m': [1 * u.kg, 2 * u.kg]})` keeps its column as an object-dtype column of Quantity scalars. Passing such a DataFrame to the constructor runs each of those columns through the add-column rule: the unit is registered (or the values converted to a unit declared via the `units` parameter) and plain numbers are stored. A column whose elements carry different units raises `ValueError` unless the column's unit is declared. A Quantity *array* (as opposed to a list of scalars) is already degraded to plain floats by pandas itself when the DataFrame is built, before the dataset sees it.

## What the units channel does not do

- **No unit propagation through computation.** Regression, statistics, feature selection and plotting all receive plain arrays; results carry no units.
- **No unit arithmetic in labels.** Axis labels and titles come from `self.labels` plus a unit string resolved as: an explicit `unit_labels` entry, else the declared astropy unit rendered as inline LaTeX, else nothing. No conversion or cancellation ever happens on the display string.
- **No validation on plain-array input.** Nothing stops a plain array in the wrong unit from being stored under a declared name; the declared unit is a conversion reference, not a guard on every write.

## Quick reference

| Operation | Unit behavior |
| --- | --- |
| `Dataset(..., units={...})` / `update_units({name: unit})` | Declares units; metadata only, no data change |
| `Dataset(df)` where df has object-dtype Quantity columns | Add-column rule per column: register unit (or convert to declared), store plain values |
| `add_col(Quantity, name)` with declared unit | Converts to declared unit, stores plain values |
| `add_col(Quantity, name)` with new undeclared name | Registers the Quantity's unit, stores plain values |
| `add_col([Q1, Q2, ...], name)`, declared unit | Every element converted to the declared unit |
| `add_col([Q1, Q2, ...], name)`, new undeclared name | Registered only if all elements carry the same unit as written (`kg` ≠ `1000 g`); otherwise `ValueError` (never merged into a common unit) |
| `add_col(plain array, name)` | Stored as is, unit not checked |
| `ds[name] = Quantity`, new name | Routed through `add_col` (same rules) |
| `ds[name] = Quantity` or sequence of Quantity scalars, existing name | Converted to the declared unit; `ValueError` if undeclared |
| `ds[['a', 'b']] = value2d` | Per column: existing names update, new names add (same rules) |
| `get_data_by_name(name, with_unit=True)`, declared | Returns `Quantity` in the declared unit |
| `get_data_by_name(name, with_unit=True)`, undeclared | Returns plain ndarray |
| `get_data_by_name('log10@name' / '..._snr' / '..._err', with_unit=True)` | Plain ndarray; `with_unit` ignored |
| Plotting (`trend`, `heatmap`, `corner`, ...) | Plain data; unit string = `unit_labels` entry, else declared `units` unit as inline LaTeX, else none |

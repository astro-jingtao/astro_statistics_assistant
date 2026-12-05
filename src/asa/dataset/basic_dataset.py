"""Basic column-oriented dataset on top of a pandas DataFrame.

This module provides BasicDataset, a column-style wrapper around a pandas
DataFrame with per-column metadata (labels, units, unit labels and ranges)
and name-based data access. Column names support the '{op}@{name}'
transformed-column syntax (ops mapped by OP_MAP / OP_MAP_LABEL) and the
'{name}_snr' / '{name}_err' postfix conventions; subsamples can be given as
None, a bool array, or a string naming a bool column or an inequality
expression (parsed by inequality_utlis).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import astropy.units as u
import numpy as np
import pandas as pd

from asa import uncertainty as unc
from asa.binning_methods import binned_statistic_2d_robust, binned_statistic_robust
from asa.dataset.inequality_utlis import is_inequality, parse_and_or, parse_inequality, parse_op
from asa.dataset.labels import OP_MAP_LABEL, _get_label_by_name
from asa.utils import flag_bad, is_string_or_list_of_string, list_reshape, string_to_list

_range = range


def _is_quantity_scalar_sequence(value: Any) -> bool:
    """Return True for a non-empty sequence whose first element is a Quantity.

    The recognized shapes are a list, a tuple or an object ndarray whose
    first element is a Quantity (the shape in which a column of Quantity
    scalars reaches the dataset); anything else gives False.

    Parameters
    ----------
    value : Any
        The object to test.

    Returns
    -------
    bool
        Whether value looks like a sequence of Quantity scalars.
    """
    if isinstance(value, (list, tuple)):
        return len(value) > 0 and isinstance(value[0], u.Quantity)
    return (
        isinstance(value, np.ndarray)
        and value.dtype == object
        and value.size > 0
        and isinstance(value.flat[0], u.Quantity)
    )


class BasicDataset:
    """Column-oriented wrapper around a pandas DataFrame with per-column metadata.

    The data live in self.data (a pandas DataFrame, one column per variable),
    while per-column configuration is stored in dict attributes keyed by
    column name: labels (display labels), units (astropy units), unit_labels
    (unit display strings) and ranges (plot ranges).

    Besides plain column names, name-based access also accepts:
        '{op}@{name}': transformed column, e.g. 'log10@mass' applies
            OP_MAP['log10'] to column 'mass' (OP_MAP_LABEL maps the op to a
            label prefix).
        '{name}_{snr_postfix}' / '{name}_{err_postfix}': signal-to-noise and
            uncertainty names derived from '{name}'.

    Attributes
    ----------
    data : DataFrame
        The data, one column per variable.
    labels : dict
        Display label of each column, keyed by column name.
    ranges : dict
        Plot range [min, max] of each column (None when unset), keyed by
        column name.
    units : dict
        astropy unit of each column, keyed by column name.
    unit_labels : dict
        Unit display string of each column, keyed by column name.
    snr_postfix : str
        Postfix of the '{name}_{snr_postfix}' naming convention.
    err_postfix : str
        Postfix of the '{name}_{err_postfix}' naming convention.
    OP_MAP : dict
        Mapping of op to the transform applied by '{op}@{name}' names.
    OP_MAP_LABEL : dict
        Mapping of op to the label prefix used for '{op}@{name}' names.
    OP_SNR_MAP : dict
        Mapping of op to the function propagating a column's snr through
        the transform.
    OP_ERR_MAP : dict
        Mapping of op to the function propagating a column's uncertainty
        through the transform.
    gdn : callable
        Short alias of get_data_by_name.
    gdns : callable
        Short alias of get_data_by_names.
    gln : callable
        Short alias of get_label_by_name.
    glns : callable
        Short alias of get_labels_by_names.
    """

    # TODO: auto complete for self['x']
    # TODO: DF to AASTeX tabel. Maybe ref to: https://github.com/liuguanfu1120/Excel-to-AASTeX/blob/main/xlsx-to-AAS-table.ipynb
    # TODO: better OP_MAP_LABEL with format string.
    # TODO: dict as input
    # TODO: check if - in name, we require the key should be a legal var name

    OP_MAP: dict[str, Callable] = {"log10": np.log10, "square": np.square}
    OP_MAP_LABEL: dict[str, str] = OP_MAP_LABEL
    OP_SNR_MAP: dict[str, Callable] = {"log10": unc.log10_snr, "square": unc.square_snr}
    OP_ERR_MAP: dict[str, Callable] = {"log10": unc.log10, "square": unc.square}

    def __init__(
        self,
        data: Any,
        names: list[str] | None = None,
        labels: dict | list | None = None,
        *,
        ranges: dict | list | None = None,
        unit_labels: dict | list | None = None,
        units: dict | list | None = None,
        snr_postfix: str = "snr",
        err_postfix: str = "err",
    ) -> None:
        """Initialize the dataset.

        Parameters
        ----------
        data : DataFrame or array_like
            A DataFrame is stored as is (and renamed when names is given);
            anything else is passed to pd.DataFrame(data, columns=names).
            Columns of Quantity scalars (object dtype) are ingested through
            the add-column rule: stored as plain values with their unit
            registered (see add_col).
        names : list of str or None, optional
            Column names; if None, taken from the DataFrame columns, or
            generated as 'x0', 'x1', ... Default is None.
        labels : dict, list or None, optional
            Per-column display labels, keyed by column name (dict) or
            aligned positionally with names (list); None means no
            configuration. Default is None.
        ranges : dict, list or None, optional
            Per-column ranges, keyed by column name (dict) or aligned
            positionally with names (list); None means no configuration.
            Default is None.
        unit_labels : dict, list or None, optional
            Per-column unit display strings, keyed by column name (dict) or
            aligned positionally with names (list); None means no
            configuration. Default is None.
        units : dict, list or None, optional
            Per-column astropy units, keyed by column name (dict) or
            aligned positionally with names (list); None means no
            configuration. Default is None.
        snr_postfix : str, optional
            Postfix of the '{name}_snr' naming convention. Default is 'snr'.
        err_postfix : str, optional
            Postfix of the '{name}_err' naming convention. Default is 'err'.

        Raises
        ------
        ValueError
            If labels, ranges, unit_labels or units is neither a dict, a
            list nor None; or a Quantity-scalar column cannot be ingested
            (a non-Quantity element, or mixed units while no unit is
            declared for the column, see _quantity_sequence_to_quantity).
        """

        # self.names: np.ndarray

        self.data: pd.DataFrame
        self.labels: dict[str, str]
        self.ranges: dict[str, list | None]
        self.unit_labels: dict[str, str]
        self.units: dict[str, u.Unit]

        self.snr_postfix: str = snr_postfix
        self.err_postfix: str = err_postfix

        if isinstance(data, pd.DataFrame):
            self.data = data
            if names is None:
                names = data.columns
            else:
                self.data.columns = names
        else:
            self.data = pd.DataFrame(data, columns=names)
            if names is None:
                names = [f"x{i}" for i in range(data.shape[1])]
                self.data.columns = names

        self.labels = self._init_parameter(labels, "labels", names)
        self.ranges = self._init_parameter(ranges, "ranges", names)
        self.unit_labels = self._init_parameter(unit_labels, "unit_labels", names)
        self.units = self._init_parameter(units, "units", names)

        self._normalize_quantity_columns()

    def _normalize_quantity_columns(self) -> None:
        """Ingest object-dtype columns of Quantity scalars (helper of __init__).

        A DataFrame built as pd.DataFrame({'m': [1 * u.kg, 2 * u.kg]})
        keeps its column as Quantity scalars. Each such column goes through
        the add-column rule (see add_col): converted to the declared unit
        when there is one, otherwise its elements must all be Quantities
        carrying the same unit (as written), which is registered in
        self.units. Plain values are stored. An empty dataset is left as is.
        """
        if self.data.shape[0] == 0:
            return
        for i, name in enumerate(self.names):
            # positional access: the raw DataFrame may carry int columns
            col = self.data.iloc[:, i]
            if col.dtype != object:
                continue
            values = col.to_numpy()
            if not _is_quantity_scalar_sequence(values):
                continue
            self.data[name] = self._register_quantity_column(
                self._quantity_sequence_to_quantity(name, values), name
            )

    def _init_parameter(
        self, parameter: dict | list | None, parameter_name: str, names: list[str]
    ) -> dict:
        """Normalize a per-column config parameter to a dict.

        A dict is returned as is, a list is zipped with names, None becomes
        an empty dict, and anything else raises ValueError.

        Parameters
        ----------
        parameter : dict, list or None
            The per-column configuration to normalize.
        parameter_name : str
            Name of the parameter, used in the error message.
        names : list of str
            The column names a list is zipped with.

        Returns
        -------
        dict
            The configuration keyed by column name.

        Raises
        ------
        ValueError
            If parameter is neither a dict, a list nor None.
        """

        if isinstance(parameter, dict):
            return parameter
        if isinstance(parameter, list):
            return {name: parameter[i] for i, name in enumerate(names)}
        if parameter is None:
            return {}
        raise ValueError(f"{parameter_name} should be dict or list")

    @property
    def names(self) -> np.ndarray:
        """Column names as a numpy unicode array.

        Returns
        -------
        ndarray
            The column names, as a '<U64' string array.
        """
        return np.asarray(self.data.columns, dtype="<U64")

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the underlying DataFrame.

        Returns
        -------
        tuple
            (n_rows, n_columns) of self.data.
        """
        return self.data.shape

    def _name_to_col_idx(self, key: str | list[str]) -> int | list[int]:
        """Resolve a column name, or a list of names, to positional indices.

        Shared helper of __getitem__, __setitem__, del_col and
        string_to_subsample.

        Parameters
        ----------
        key : str or list of str
            A column name, or a list of column names.

        Returns
        -------
        int or list of int
            The positional column index (str key), or one index per name
            (list key).

        Raises
        ------
        ValueError
            For an unknown name (raised by list.index).
        """
        names_list = list(self.names)
        if isinstance(key, str):
            return names_list.index(key)
        return [names_list.index(this_k) for this_k in key]

    def __iter__(self) -> Iterator[str]:
        """Iterate over the column names."""
        return iter(self.data.columns)

    def __contains__(self, key: str) -> bool:
        """Return True if key is a column name."""
        return key in self.data.columns

    def _iloc_key(self, key: tuple) -> tuple[Any, Any]:
        """Resolve a (rows, columns) tuple key to the iloc pair.

        Shared helper of __getitem__ and __setitem__; the column part may be
        a column name or a list of names.

        Parameters
        ----------
        key : tuple
            The (rows, columns) key.

        Returns
        -------
        tuple
            The (rows, columns) pair accepted by DataFrame.iloc, string
            columns resolved to positional indices.

        Raises
        ------
        ValueError
            If key is not of length 2, or its row part is a string or a
            list of strings.
        """
        if len(key) != 2:
            raise ValueError("key should be a tuple of length 2")
        if is_string_or_list_of_string(key[0]):
            raise ValueError("key[0] can not be string or list of string")
        if is_string_or_list_of_string(key[1]):
            k1_idx, k2 = key
            return k1_idx, self._name_to_col_idx(k2)
        return key

    def __getitem__(self, key: Any) -> pd.DataFrame | pd.Series:
        """Select data by column name or by positional index.

        Parameters
        ----------
        key : str, list of str, tuple or other
            A str or a list of str selects columns by name. A (rows,
            columns) tuple is an iloc-style selection whose column part may
            also be a column name or a list of names. Anything else is
            passed to self.data.iloc as the row selection.

        Returns
        -------
        Series, DataFrame, scalar or ndarray
            A pd.Series for a str key, a pd.DataFrame for a list of str;
            for a tuple key or a row selection, whatever DataFrame.iloc
            yields for the combination (scalar, pd.Series or pd.DataFrame).

        Raises
        ------
        ValueError
            For an unknown column name, or an invalid tuple key (see
            _iloc_key).
        """

        if isinstance(key, tuple):
            return self.data.iloc[self._iloc_key(key)]
        if is_string_or_list_of_string(key):
            return self.data.iloc[:, self._name_to_col_idx(key)]
        return self.data.iloc[key]

    def _quantity_to_declared_unit(self, name: str, value: Any) -> Any:
        """Convert a Quantity to the unit declared for name, and strip it.

        Helper of _update_col (the modify-existing-column rule).

        Parameters
        ----------
        name : str
            Name of the existing column.
        value : Any
            The value assigned to the column.

        Returns
        -------
        Any
            A Quantity is converted to the declared unit and stripped to its
            values; anything that is not a Quantity passes through
            unchanged.

        Raises
        ------
        ValueError
            If value is a Quantity and no unit is declared for name.
        """
        if not isinstance(value, u.Quantity):
            return value
        if name in self.units:
            return value.to(self.units[name]).value
        raise ValueError(
            f"You are trying to set a column with unit, but the unit of {name} is not specified in the dataset. Please specify the unit of {name} first."
        )

    def _quantity_to_values_and_unit(self, name: str, value: Any) -> tuple[Any, u.UnitBase | None]:
        """Reduce a value for a new column to plain values and its unit.

        Helper of add_col and _normalize_quantity_columns (the
        add-new-column rule).

        Parameters
        ----------
        name : str
            Name of the new column.
        value : Any
            The value to store.

        Returns
        -------
        tuple
            (values, unit_to_register). A Quantity is converted to the unit
            declared for name when there is one (unit_to_register None),
            otherwise stripped to its values with its own unit returned for
            registration in self.units. Anything that is not a Quantity
            passes through unchanged, with unit_to_register None.
        """
        if not isinstance(value, u.Quantity):
            return value, None
        if name in self.units:
            return value.to(self.units[name]).value, None
        return value.value, value.unit

    def _quantity_sequence_to_quantity(self, name: str, values: Any) -> u.Quantity:
        """Collapse a sequence of Quantity scalars into one Quantity.

        Helper of _update_col, add_col and _normalize_quantity_columns.

        When the unit of name is declared, every element is converted to it.
        Otherwise all elements must carry the same unit, which becomes the
        unit of the result. Units are told apart by their hash, i.e. by the
        unit as written: `kg` and `1000 g` are two different units, so a
        column mixing them raises ValueError instead of being merged into a
        common unit.

        Parameters
        ----------
        name : str
            Name of the column the values belong to.
        values : sequence of Quantity
            The Quantity scalars to collapse.

        Returns
        -------
        Quantity
            One Quantity holding all the values, in the declared or the
            common unit.

        Raises
        ------
        ValueError
            If an element is not a Quantity; if the units differ while no
            unit is declared for name; or if an element cannot be converted
            to the target unit.
        """
        elements = list(values)
        if not all(isinstance(v, u.Quantity) for v in elements):
            raise ValueError(f"Every element of column {name} must be a Quantity.")
        unit = self.units.get(name)
        if unit is None:
            unit = elements[0].unit
            if len({v.unit for v in elements}) > 1:
                units = ", ".join(dict.fromkeys(str(v.unit) for v in elements))
                raise ValueError(
                    f"The elements of column {name} have different units ({units}); convert them to one unit, or declare the unit of {name} in the dataset first."
                )
        try:
            return u.Quantity([v.to_value(unit) for v in elements], unit)
        except u.UnitConversionError as err:
            raise ValueError(
                f"The elements of column {name} have different, non-convertible units."
            ) from err

    def _update_col(self, name: str, value: Any) -> None:
        """Update an existing column in place.

        The canonical modify-existing-column entry; __setitem__ routes here.
        A Quantity, or a sequence of Quantity scalars, is converted to the
        unit declared for name and stripped to its values; for an undeclared
        name it raises ValueError. Anything else replaces the column as is
        (the column takes the dtype of the value, e.g. bool for a mask).

        Parameters
        ----------
        name : str
            Name of the existing column.
        value : Any
            The new column values.

        Raises
        ------
        ValueError
            If value is a Quantity (or a sequence of Quantity scalars) and
            no unit is declared for name, or if the sequence mixes units
            (see _quantity_sequence_to_quantity).
        """
        if _is_quantity_scalar_sequence(value):
            value = self._quantity_sequence_to_quantity(name, value)
        value = self._quantity_to_declared_unit(name, value)
        self.data[name] = value

    def _setitem_names(self, key: str | list[str], value: Any) -> None:
        """Assign by column name(s) (helper of __setitem__).

        A str key updates an existing column or adds a new one; a
        list-of-str key routes every column through the two canonical
        entries, adding the new ones (value[:, i] each) and then updating
        the existing ones.

        Parameters
        ----------
        key : str or list of str
            The name(s) of the column(s) to assign.
        value : Any
            The column value (str key), or a 2D array-like whose column i
            belongs to key[i] (list key).
        """
        if isinstance(key, str):
            if key in self.names:
                self._update_col(key, value)
            else:
                self.add_col(value, key)
            return

        old_pairs = [(this_k, i) for i, this_k in enumerate(key) if this_k in self.names]
        new_pairs = [(this_k, i) for i, this_k in enumerate(key) if this_k not in self.names]
        for this_k, i in new_pairs:
            self.add_col(value[:, i], this_k)
        for this_k, i in old_pairs:
            self._update_col(this_k, value[:, i])

    def __setitem__(self, key: Any, value: Any) -> None:
        """Assign by column name or by positional index.

        A str key updates an existing column (via _update_col) or adds a new
        column (via add_col) when the name is unknown. A Quantity assigned
        to an existing column is converted to its declared unit (ValueError
        if undeclared); a Quantity added as a new column registers its unit
        (see add_col). A sequence of Quantity scalars follows the same two
        rules. A list-of-str key updates the existing columns and adds the
        missing ones through the same two entries. Tuple keys follow
        __getitem__ (rows, columns; the column part may be names), and any
        other key is a row selection passed to self.data.iloc.

        Parameters
        ----------
        key : str, list of str, tuple or other
            A str names one column to update or add; a list of str names
            several columns (value is then 2D, one column per name); a
            tuple is a (rows, columns) key as in __getitem__; anything else
            is a row selection passed to self.data.iloc.
        value : Any
            The value to assign: the column value for a str key, a 2D
            array-like for a list-of-str key, otherwise what DataFrame.iloc
            accepts.

        Raises
        ------
        ValueError
            Through _update_col or add_col: a Quantity for a column with no
            declared unit, or a new column that cannot be added (see
            add_col); or an invalid tuple key (see _iloc_key).
        """

        if isinstance(key, tuple):
            self.data.iloc[self._iloc_key(key)] = value
        elif is_string_or_list_of_string(key):
            self._setitem_names(key, value)
        else:
            self.data.iloc[key] = value

    def __repr__(self) -> str:
        """Return str(self)."""
        return self.__str__()

    def __str__(self) -> str:
        """Return a short multi-line summary (shape, names, labels)."""
        summary_string = "" + "Dataset summary:\n"
        summary_string += f"  Data shape: {self.shape}\n"
        summary_string += f"  Names: {self.names}\n"
        label_lst = [self.labels.get(name, name) for name in self.names]
        summary_string += f"  Labels: {label_lst}\n"
        return summary_string

    def update_labels(self, labels_dict: dict[str, str]) -> None:
        """Update self.labels from a {name: label} dict.

        Parameters
        ----------
        labels_dict : dict
            {column name: display label} entries to add or override.
        """
        self.labels.update(labels_dict)

    def update_unit_labels(self, unit_labels_dict: dict[str, str]) -> None:
        """Update self.unit_labels from a {name: unit label} dict.

        Parameters
        ----------
        unit_labels_dict : dict
            {column name: unit display string} entries to add or override.
        """
        self.unit_labels.update(unit_labels_dict)

    def update_names(self, names_dict: dict[str, str]) -> None:
        """Rename columns in place from an {old name: new name} dict.

        Only the columns of self.data are renamed; the keys of labels,
        ranges, unit_labels and units keep the old names.

        Parameters
        ----------
        names_dict : dict
            {old column name: new column name} entries.
        """
        self.data.rename(columns=names_dict, inplace=True)

    def update_ranges(self, ranges_dict: dict[str, list | None]) -> None:
        """Update self.ranges from a {name: range} dict.

        Parameters
        ----------
        ranges_dict : dict
            {column name: [min, max] range or None} entries to add or
            override.
        """
        self.ranges.update(ranges_dict)

    def update_units(self, units_dict: dict[str, u.Unit]) -> None:
        """Update self.units from a {name: astropy unit} dict.

        Parameters
        ----------
        units_dict : dict
            {column name: astropy unit} entries to add or override.
        """
        self.units.update(units_dict)

    def summary(self, *, stats_info: bool = False) -> None:
        """Print the dataset summary.

        Parameters
        ----------
        stats_info : bool, optional
            If True, also print self.data.describe(). Default is False.
        """
        print(str(self))
        if stats_info:
            print(self.data.describe())

    def add_col(self, new_cols: Any, new_names: str | list[str]) -> None:
        """Add new column(s) to the dataset.

        The canonical add-new-column entry; __setitem__ and the constructor
        route here.

        An astropy Quantity can only be added as a single column. When the
        unit of the target name is declared in self.units the Quantity is
        converted to it; otherwise the Quantity's own unit is registered in
        self.units for that name. Either way plain values are stored. The
        same rules apply to a sequence of Quantity scalars (a list, a tuple
        or an object ndarray), whose elements must then carry the same unit
        (compared as written: `kg` and `1000 g` differ) unless the target
        unit is declared; a mixed column raises ValueError instead of being
        merged into a common unit.

        Parameters
        ----------
        new_cols : scalar, array_like, or list or tuple of them
            A list (or tuple) of length (n_features, ) adds one column per
            element; it is the only way to add multiple columns carrying
            units. Otherwise a scalar fills one column, a 1D array-like must
            match the dataset length, and a 2D array-like must match it in
            rows and in the number of columns.
        new_names : str or list of str
            Names of the new column(s), (n_features, ); must not already
            exist.

        Raises
        ------
        ValueError
            If a name already exists; if the shape of new_cols fits neither
            new_names nor the dataset length (see _check_column_shape); if a
            Quantity is added for more than one name; or if a column of
            Quantity scalars mixes units or cannot be converted to the
            declared unit.
        """

        new_names = string_to_list(new_names)

        for name in new_names:
            if name in self.names:
                raise ValueError(f"{name} already exists in the dataset")

        n_names = len(new_names)

        if isinstance(new_cols, (list, tuple)):
            if n_names == len(new_cols):
                for nc, nn in zip(new_cols, new_names):
                    self.add_col(nc, nn)
                return
            # a sequence of Quantity scalars for one column must be
            # collapsed BEFORE asanyarray: numpy would call float() on the
            # elements (TypeError) instead of building a Quantity
            if n_names == 1 and _is_quantity_scalar_sequence(new_cols):
                new_cols = self._quantity_sequence_to_quantity(new_names[0], new_cols)

        new_cols = self._asarray_column(new_cols, new_names[0])
        self._check_column_shape(new_cols, n_names)
        new_cols = self._apply_unit_rule(new_cols, new_names)

        self.data.loc[:, new_names] = new_cols

    @staticmethod
    def _asarray_column(new_cols: Any, name: str) -> Any:
        """Convert the new column(s) with np.asanyarray.

        A sequence of Quantity scalars with non-convertible units becomes a
        clear ValueError.

        Parameters
        ----------
        new_cols : Any
            The new column(s).
        name : str
            Name of the new column, used in the error message.

        Returns
        -------
        Any
            new_cols as an array; a Quantity stays a Quantity.

        Raises
        ------
        ValueError
            If np.asanyarray raises a UnitConversionError (Quantity scalars
            with different, non-convertible units).
        """
        # should use asanyarray to handle Quantity
        try:
            return np.asanyarray(new_cols)
        except u.UnitConversionError as err:
            raise ValueError(
                f"The elements of the new column {name} have different, non-convertible units."
            ) from err

    def _check_column_shape(self, new_cols: Any, n_names: int) -> None:
        """Check the new column(s) against the number of names and the dataset length.

        A scalar needs one name, a 1D array must match the dataset length,
        and a 2D array must match both.

        Parameters
        ----------
        new_cols : ndarray or Quantity
            The new column(s), after np.asanyarray.
        n_names : int
            The number of new column names.

        Raises
        ------
        ValueError
            If new_cols has more than two dimensions, or its shape fits
            neither n_names nor the dataset length.
        """
        if new_cols.ndim == 0:
            if n_names > 1:
                raise ValueError(
                    f"new_cols can only be a scalar if new_names has length 1, but got {n_names} \n consider use list (or tuple) of scaler instead."
                )
        elif new_cols.ndim == 1:
            if n_names > 1:
                raise ValueError(f"1 columns, but {n_names} names")
            if new_cols.shape[0] != self.shape[0]:
                raise ValueError(
                    f"new_cols has length {new_cols.shape[0]}, but the dataset has {self.shape[0]} rows"
                )
        elif new_cols.ndim == 2:
            if new_cols.shape[1] != n_names:
                raise ValueError(f"{new_cols.shape[1]} columns, but {n_names} names")
            if new_cols.shape[0] != self.shape[0]:
                raise ValueError(
                    f"new_cols has {new_cols.shape[0]} rows, but the dataset has {self.shape[0]} rows"
                )
        else:
            raise ValueError(f"Unexpected ndim of new_cols: {new_cols.ndim}")

    def _apply_unit_rule(self, new_cols: Any, new_names: list[str]) -> Any:
        """Apply the add-new-column unit rule to new_cols.

        A Quantity, or an object array of Quantity scalars, is converted to
        the unit declared for its name (or its own unit is registered in
        self.units) and reduced to plain values; anything else is returned
        unchanged.

        Parameters
        ----------
        new_cols : Any
            The new column(s), after np.asanyarray.
        new_names : list of str
            Names of the new column(s).

        Returns
        -------
        Any
            The plain values for a Quantity (or an object array of Quantity
            scalars), with the unit registered in self.units when none was
            declared; new_cols unchanged otherwise.

        Raises
        ------
        ValueError
            If a Quantity is added for more than one name, or the elements
            of an object array of Quantity scalars mix units (see
            _quantity_sequence_to_quantity).
        """
        if isinstance(new_cols, u.Quantity):
            if len(new_names) > 1:
                raise ValueError(
                    "Multiple columns with unit can only be added by using new_cols as a list (or tuple) of array-like or scaler with length (n_features, )"
                )
            return self._register_quantity_column(new_cols, new_names[0])

        if new_cols.ndim == 1 and len(new_names) == 1 and _is_quantity_scalar_sequence(new_cols):
            # an object array of Quantity scalars: collapse to one unit
            quantity = self._quantity_sequence_to_quantity(new_names[0], new_cols)
            return self._register_quantity_column(quantity, new_names[0])

        return new_cols

    def _register_quantity_column(self, quantity: u.Quantity, name: str) -> np.ndarray:
        """Reduce a Quantity for a new column to plain values.

        Goes through _quantity_to_values_and_unit and registers the unit in
        self.units when none is declared for name.

        Parameters
        ----------
        quantity : Quantity
            The column values, as one Quantity.
        name : str
            Name of the new column.

        Returns
        -------
        ndarray
            The plain values to store.
        """
        values, unit_to_register = self._quantity_to_values_and_unit(name, quantity)
        if unit_to_register is not None:
            self.units[name] = unit_to_register
        return values

    def add_row(self, new_rows: Any) -> None:
        """Append row(s) to the dataset and reset the row index.

        The input is normalized with np.atleast_2d, so a flat list
        [v1, v2, ...] means one row to append, not one column.

        Parameters
        ----------
        new_rows : array_like
            The row(s) to append: a flat array is one row, a 2D array is
            several rows; the row length must equal the number of columns.

        Raises
        ------
        ValueError
            If the row length does not equal the number of columns (raised
            by pd.DataFrame).
        """
        # atleast_2d so a flat single row ([v1, v2, ...]) is not mistaken
        # for one column of several rows by pd.DataFrame
        new_rows = np.atleast_2d(np.asarray(new_rows))
        self.data = pd.concat(
            [self.data, pd.DataFrame(new_rows, columns=self.names)], axis=0, ignore_index=True
        )

    def del_col(self, key: Any) -> None:
        """Delete column(s) by column name or positional index.

        Only self.data is changed; labels, ranges, unit_labels and units
        keep their entries for the deleted column(s).

        Parameters
        ----------
        key : str, list of str, int or list of int
            The column name(s), or the positional index (indices), to
            delete.

        Raises
        ------
        ValueError
            For an unknown column name.
        """
        if is_string_or_list_of_string(key):
            self._del_col(self._name_to_col_idx(key))
        else:
            self._del_col(key)

    def _del_col(self, key: Any) -> None:
        """Drop column(s) by positional index (helper of del_col)."""
        # self.data in a Pandas DataFrame
        self.data.drop(self.names[key], axis=1, inplace=True)

    def del_row(self, nrow: int | list[int] | np.ndarray) -> None:
        """Delete row(s) by positional index and reset the row index.

        Parameters
        ----------
        nrow : int, list of int or ndarray
            The positional row index (indices) to delete.
        """
        self.data.drop(nrow, axis=0, inplace=True)
        # reindex
        self.data.reset_index(drop=True, inplace=True)

    def remove_snr_postfix(self, name: str) -> str:
        """Strip the '_{snr_postfix}' suffix from a name.

        Parameters
        ----------
        name : str
            A name ending with '_{snr_postfix}'.

        Returns
        -------
        str
            The name without the suffix.

        Raises
        ------
        ValueError
            When the name does not end with the suffix.
        """
        if name.endswith(f"_{self.snr_postfix}"):
            return name[: -len(self.snr_postfix) - 1]
        raise ValueError(f"{name} does not end with _{self.snr_postfix}")

    def remove_err_postfix(self, name: str) -> str:
        """Strip the '_{err_postfix}' suffix from a name.

        Parameters
        ----------
        name : str
            A name ending with '_{err_postfix}'.

        Returns
        -------
        str
            The name without the suffix.

        Raises
        ------
        ValueError
            When the name does not end with the suffix.
        """
        if name.endswith(f"_{self.err_postfix}"):
            return name[: -len(self.err_postfix) - 1]
        raise ValueError(f"{name} does not end with _{self.err_postfix}")

    def is_legal_name(self, name: str) -> bool:
        """Check whether a name resolves to data in this dataset.

        Recognizes the '{op}@{name}' transform syntax (op must be in OP_MAP)
        and the '_{snr_postfix}' / '_{err_postfix}' suffixes, applied
        recursively, falling back to membership in the column names.

        Parameters
        ----------
        name : str
            The name to check.

        Returns
        -------
        bool
            True if the name is a column, a '{op}@{name}' transform of a
            legal name whose op is in OP_MAP, or a legal name carrying a
            '_{snr_postfix}' / '_{err_postfix}' suffix.
        """
        if name.endswith(f"_{self.snr_postfix}"):
            return self.is_legal_name(self.remove_snr_postfix(name))
        if name.endswith(f"_{self.err_postfix}"):
            return self.is_legal_name(self.remove_err_postfix(name))
        if "@" in name:
            op, name = name.split("@")
            return self.is_legal_name(name) & (op in self.OP_MAP)
        return name in self.names

    def get_data_by_name(
        self, name: str, *, subsample: str | np.ndarray | None = None, with_unit: bool = False
    ) -> np.ndarray:
        """Return the data of one column as a numpy array, after subsampling.

        Parameters
        ----------
        name : str
            A plain column name; '{op}@{name}' for a transformed column
            (e.g. 'log10@x'); or a name with '_{snr_postfix}' /
            '_{err_postfix}' postfix to get the signal-to-noise ratio or the
            uncertainty (see get_snr_by_name / get_err_by_name).
        subsample : str, ndarray or None, optional
            Passed to get_subsample; None uses all samples. Default is None.
        with_unit : bool, optional
            If True, return the data with unit; if False, without. Ignored
            for snr, err and '{op}@' names. Default is False.

        Returns
        -------
        ndarray
            The subsampled column values; a Quantity when with_unit is True
            (plain names only).

        Raises
        ------
        ValueError
            For an unknown column name, or an invalid subsample string (see
            string_to_subsample).
        """
        # sourcery skip: remove-unnecessary-else, swap-if-else-branches
        if name.endswith(f"_{self.snr_postfix}"):
            data = self.get_snr_by_name(name)
        elif name.endswith(f"_{self.err_postfix}"):
            data = self.get_err_by_name(name)
        elif "@" in name:
            op, name = name.split("@")
            data = self.OP_MAP[op](self[name].to_numpy())
        else:
            if with_unit:
                data = self[name].to_numpy() * self.get_unit_by_name(name)
            else:
                data = self[name].to_numpy()

        subsample = self.get_subsample(subsample)
        return data[subsample]

    gdn = get_data_by_name

    def get_snr_by_name(self, snr_name: str) -> np.ndarray:
        """Return the signal-to-noise ratio (snr) of a column as a numpy array.

        If the name itself is a column, return it directly. Otherwise the snr
        is derived as |{data_name}| / '{data_name}_{err_postfix}' when that
        err column exists, or propagated through the op by OP_SNR_MAP for
        '{op}@' names; a ValueError is raised if neither can be found.

        Parameters
        ----------
        snr_name : str
            '[{op}@]{data_name}_{snr_postfix}' ([] marks the optional part).

        Returns
        -------
        ndarray
            The snr values.

        Raises
        ------
        ValueError
            If neither the snr name nor the corresponding err column can be
            found.
        """
        if "@" in snr_name:
            op, snr_name = snr_name.split("@")
            data_name = self.remove_snr_postfix(snr_name)
            return self.OP_SNR_MAP[op](
                self.get_data_by_name(data_name), self.get_data_by_name(snr_name)
            )
        # sourcery skip: remove-unnecessary-else
        # if in names, just return it
        if snr_name in self.names:
            return self[snr_name].to_numpy()
        # if not in names, try to find the snr
        data_name = self.remove_snr_postfix(snr_name)
        err_name = f"{data_name}_{self.err_postfix}"
        if err_name in self.names:
            return np.abs(self[data_name].to_numpy()) / self[err_name].to_numpy()
        raise ValueError(f"can not find err_name: {err_name}, nor snr_name: {snr_name}")

    def get_err_by_name(self, err_name: str) -> np.ndarray:
        """Return the uncertainty (err) of a column as a numpy array.

        If the name itself is a column, return it directly. Otherwise the err
        is derived as |{data_name}| / '{data_name}_{snr_postfix}' when that
        snr column exists, or propagated through the op by OP_ERR_MAP for
        '{op}@' names; a ValueError is raised if neither can be found.

        Parameters
        ----------
        err_name : str
            '[{op}@]{data_name}_{err_postfix}' ([] marks the optional part).

        Returns
        -------
        ndarray
            The uncertainty values.

        Raises
        ------
        ValueError
            If neither the err name nor the corresponding snr column can be
            found.
        """

        if "@" in err_name:
            op, err_name = err_name.split("@")
            data_name = self.remove_err_postfix(err_name)
            return self.OP_ERR_MAP[op](
                self.get_data_by_name(data_name), self.get_data_by_name(err_name)
            )
        # sourcery skip: remove-unnecessary-else
        # if in names, just return it
        data_name = self.remove_err_postfix(err_name)
        if err_name in self.names:
            return self[err_name].to_numpy()
        # if not in names, try to find the snr
        snr_name = f"{data_name}_{self.snr_postfix}"
        if snr_name in self.names:
            return np.abs(self[data_name].to_numpy()) / self[snr_name].to_numpy()
        raise ValueError(f"can not find err_name: {err_name}, nor snr_name: {snr_name}")

    def get_data_by_names(
        self, names: str | list[str], *, subsample: str | np.ndarray | None = None
    ) -> np.ndarray:
        """Return the data of the given columns as a 2D array, optionally subsampled.

        Parameters
        ----------
        names : str or list of str
            The column names, in the order of the result's columns.
        subsample : str, ndarray or None, optional
            Passed to get_data_by_name; None uses all samples. Default is
            None.

        Returns
        -------
        ndarray
            Array of shape (n_samples, n_names) holding the column values.
        """
        return np.asarray([self.get_data_by_name(name, subsample=subsample) for name in names]).T

    gdns = get_data_by_names

    def get_label_by_name(
        self, name: str, *, with_unit: bool = True, op_bracket: str = "{label}"
    ) -> str:
        """Return the display label of one column name.

        The label comes from self.labels (falling back to the name itself),
        plus the unit string when with_unit is True: an explicit
        unit_labels entry wins, else the declared astropy unit rendered as
        inline LaTeX. For '{op}@{name}' names the op label (OP_MAP_LABEL)
        is prefixed and the base label is wrapped with op_bracket.

        Parameters
        ----------
        name : str
            The column name, plain or in the '{op}@{name}' form.
        with_unit : bool, optional
            Whether to append the unit label. Default is True.
        op_bracket : str, optional
            Format for the bracketed part of '{op}@{name}' labels. Default
            is '{label}'.

        Returns
        -------
        str
            The display label.
        """
        # sourcery skip: remove-unnecessary-else, swap-if-else-branches

        unit_label = self.get_unit_label_by_name(name) if with_unit else ""

        return _get_label_by_name(
            name,
            self.labels,
            unit_label=unit_label,
            op_bracket=op_bracket,
            op_map_label=self.OP_MAP_LABEL,
        )

    gln = get_label_by_name

    def get_labels_by_names(
        self, names: str | list[str], *, with_unit: bool = True, op_bracket: str = "{label}"
    ) -> list[str]:
        """Return the display labels of the given column names.

        Parameters
        ----------
        names : str or list of str
            The column names, in the order of the result.
        with_unit : bool, optional
            Whether to append the unit labels. Default is True.
        op_bracket : str, optional
            Format for the bracketed part of '{op}@{name}' labels. Default
            is '{label}'.

        Returns
        -------
        list of str
            One display label per name.
        """
        return [
            self.get_label_by_name(name, with_unit=with_unit, op_bracket=op_bracket)
            for name in names
        ]

    glns = get_labels_by_names

    def get_unit_by_name(self, name: str) -> u.Unit:
        """Return the declared astropy unit of a name, or 1 (dimensionless) when none is declared.

        A '{op}@{name}' name is looked up as is; the op prefix is not
        stripped.

        Parameters
        ----------
        name : str
            The column name.

        Returns
        -------
        Unit
            The declared unit; 1 when no unit is declared.
        """
        return self.units.get(name, 1)

    def get_unit_label_by_name(self, name: str) -> str:
        """Return the unit display string of a name, or '' when none is available.

        The '{op}@' prefix is stripped first. Resolution order: an explicit
        self.unit_labels entry wins; without one, a declared astropy unit
        (self.units) is rendered as inline LaTeX; without either the result
        is ''.

        Parameters
        ----------
        name : str
            The column name; its '{op}@' prefix is ignored.

        Returns
        -------
        str
            The unit display string; '' when neither a unit label nor a unit
            is declared.
        """
        if "@" in name:
            _, name = name.split("@")
        if name in self.unit_labels:
            return self.unit_labels[name]
        unit = self.units.get(name)
        if isinstance(unit, u.UnitBase):
            latex = unit.to_string("latex_inline")
            # a dimensionless unit renders as an empty math environment
            # ('$\\mathrm{}$'); append nothing in that case
            return "" if latex == "$\\mathrm{}$" else latex
        return ""

    def get_range_by_name(self, name: str) -> list | None:
        """Return the range [min, max] declared for a name, or None.

        For '{op}@{name}' names, an explicit entry under the full name wins;
        otherwise the base name's range is mapped through the op (None when
        the base range is missing or the transformed limits are bad values).

        Parameters
        ----------
        name : str
            The column name, plain or in the '{op}@{name}' form.

        Returns
        -------
        list or None
            The [min, max] range, or None when none is available.
        """
        # sourcery skip: last-if-guard, remove-unnecessary-else
        if "@" in name:
            if name in self.ranges:
                return self.ranges[name]
            op, name = name.split("@")
            range_original = self.ranges.get(name, None)
            if range_original is None:
                return None
            range_min = self.OP_MAP[op](range_original[0])
            range_max = self.OP_MAP[op](range_original[1])
            if flag_bad(range_min) or flag_bad(range_max):
                return None
            return [self.OP_MAP[op](range_original[0]), self.OP_MAP[op](range_original[1])]
        return self.ranges.get(name, None)

    def get_subsample(
        self, subsample: str | np.ndarray | None, *, debug: bool = False
    ) -> np.ndarray:  # sourcery skip: lift-return-into-if
        """Normalize a subsample specification to a boolean ndarray.

        Parameters
        ----------
        subsample : str, ndarray or None
            None selects all samples; a str is a bool column name or an
            inequality expression (see string_to_subsample); an integer
            ndarray is interpreted as row indices; a bool ndarray is used
            as is.
        debug : bool, optional
            Passed to string_to_subsample. Default is False.

        Returns
        -------
        ndarray
            Boolean mask of shape (n_samples,).

        Raises
        ------
        ValueError
            For an invalid subsample string (see string_to_subsample).
        """
        _subsample: np.ndarray
        # TODO: 0, 1 to bool

        if subsample is None:
            _subsample = np.ones(self.data.shape[0]).astype(bool)
        elif isinstance(subsample, str):
            _subsample = self.string_to_subsample(subsample, debug=debug)
        # if only include 0 or 1, convert to bool
        # elif np.unique(subsample).tolist() in [[0], [1], [0, 1], [1, 0]]:
        #     _subsample = subsample.astype(bool)
        else:
            _subsample = subsample

        if _subsample.dtype == int:
            _subsample = self.index_to_bool_subsample(_subsample)

        return _subsample

    def index_to_bool_subsample(self, index: np.ndarray) -> np.ndarray:
        """Return an all-False bool mask with True at the given row indices.

        Parameters
        ----------
        index : ndarray of int
            The row indices to select.

        Returns
        -------
        ndarray
            Boolean mask of shape (n_samples,).
        """
        _subsample = np.zeros(self.data.shape[0]).astype(bool)
        _subsample[index] = True
        return _subsample

    def string_to_subsample(self, string: str, *, debug: bool = False) -> np.ndarray:
        """Convert a string to a boolean subsample.

        A legal column name gives that column cast to bool; any other string
        must be an inequality expression (optionally combined with & / |),
        evaluated by inequality_to_subsample. Anything else raises
        ValueError.

        Parameters
        ----------
        string : str
            A column name or an inequality expression.
        debug : bool, optional
            Passed to inequality_to_subsample. Default is False.

        Returns
        -------
        ndarray
            Boolean mask of shape (n_samples,).

        Raises
        ------
        ValueError
            If the string is neither a legal name nor an inequality.
        """
        # sourcery skip: lift-return-into-if, remove-unnecessary-else

        if not self.is_legal_name(string):
            if is_inequality(string, allow_and_or=True):
                _subsample = self.inequality_to_subsample(string, debug=debug)
            else:
                raise ValueError(f"{string} is not a legal name or inequality")
        else:
            _subsample = self[:, self._name_to_col_idx(string)].astype(bool).to_numpy()
        return _subsample

    def random_subsample(
        self,
        N: Any,
        *,
        as_bool: bool = False,
        input_subsample: str | np.ndarray | None = None,
        random_state: int | np.random.Generator | None = None,
    ) -> np.ndarray:
        """Draw a random subsample without replacement.

        Parameters
        ----------
        N : int or float
            If >= 1, the number of samples to select (1 means one sample);
            if < 1, the fraction of samples to select.
        as_bool : bool, optional
            If True, return a boolean mask; if False, the selected row
            indices. Default is False.
        input_subsample : str, ndarray or None, optional
            Subsample to draw from (see get_subsample); None draws from all
            samples. Default is None.
        random_state : int, Generator or None, optional
            Seed for the draw; the global np.random stream is never
            consumed nor seeded. Default is None.

        Returns
        -------
        ndarray
            The selected row indices, or a boolean mask of shape
            (n_samples,) when as_bool is True.

        Raises
        ------
        ValueError
            When N exceeds the number of available samples.
        """

        input_subsample = self.get_subsample(input_subsample)
        N_input_subsample = input_subsample.sum()

        if N < 1:
            N = int(N * N_input_subsample)

        if N_input_subsample < N:
            raise ValueError("N should not be larger than the number of samples in the subsample")

        rng = np.random.default_rng(random_state)
        subsample = rng.choice(N_input_subsample, N, replace=False)
        subsample = input_subsample.nonzero()[0][subsample]

        if as_bool:
            subsample = self.index_to_bool_subsample(subsample)
        return subsample

    # TODO: how about the key that do not exist in the dataset?
    def inequality_to_subsample(self, inequality_string: str, *, debug: bool = False) -> np.ndarray:
        """Evaluate a (possibly combined) inequality string to a bool subsample.

        The string is split on ~, &, | and brackets by parse_and_or; legal
        column names are replaced by their bool columns, every other token is
        evaluated as a single inequality (inequality_to_subsample_single),
        and the combined expression is then evaluated. With debug=True the
        intermediate parse results are printed.

        Parameters
        ----------
        inequality_string : str
            The inequality expression, e.g. 'x > 1 & [y < 2 | z > 3]'.
        debug : bool, optional
            If True, print the intermediate parse results. Default is False.

        Returns
        -------
        ndarray
            Boolean mask of shape (n_samples,).

        Raises
        ------
        ValueError
            For a token that is neither a legal name nor an inequality (see
            inequality_to_subsample_single).
        """
        meta_inequality_list = parse_and_or(inequality_string)
        if debug:
            print("meta_inequality_list:", meta_inequality_list)
        all_subsample = []
        j = 0

        # pylint: disable-next=consider-using-enumerate
        for i in range(len(meta_inequality_list)):
            if meta_inequality_list[i] in ["[", "]"]:
                meta_inequality_list[i] = {"[": "(", "]": ")"}[meta_inequality_list[i]]
                continue
            if meta_inequality_list[i] not in ["~", "&", "|"]:
                if self.is_legal_name(meta_inequality_list[i]):
                    meta_inequality_list[i] = (
                        f'self.string_to_subsample("{meta_inequality_list[i]}")'
                    )
                else:
                    all_subsample.append(
                        self.inequality_to_subsample_single(meta_inequality_list[i], debug=debug)
                    )
                    meta_inequality_list[i] = f"all_subsample[{j}]"
                    j += 1

        command = "".join(meta_inequality_list)
        if debug:
            # print(meta_inequality_list)
            print("command:", command)
        return eval(command)  # pylint: disable=eval-used

    def _operand_to_command(self, operand: str) -> str:
        """Rewrite an inequality operand into a Python expression.

        The operand (a column name or an arithmetic expression of names,
        parsed by parse_op) is returned with every legal column name
        replaced by a get_data_by_name call.

        Parameters
        ----------
        operand : str
            The operand, e.g. 'mass' or 'mass/luminosity'.

        Returns
        -------
        str
            The Python expression, e.g. "self.get_data_by_name('mass')".
        """
        elements = parse_op(operand)
        for k, ele in enumerate(elements):
            if self.is_legal_name(ele):
                elements[k] = f"self.get_data_by_name('{ele}')"
        return "".join(elements)

    def inequality_to_subsample_single(
        self, inequality_string: str, *, debug: bool = False
    ) -> np.ndarray:
        """Return the bool subsample of a single inequality string.

        Chained inequalities ('a > b > c') are applied pairwise, and operands
        may be column names or arithmetic expressions of them (parsed by
        parse_op). With debug=True the intermediate parses are printed.

        Parameters
        ----------
        inequality_string : str
            A single inequality, e.g. 'x > 1' or '0 < x <= 5'.
        debug : bool, optional
            If True, print the intermediate parses. Default is False.

        Returns
        -------
        ndarray
            Boolean mask of shape (n_samples,).

        Raises
        ------
        ValueError
            If the string is not an inequality.
        """
        if debug:
            print("inequality_to_subsample_single begin")

        if not is_inequality(inequality_string):
            raise ValueError(f"{inequality_string} is not an inequality")

        inequality_list = parse_inequality(inequality_string)
        subsample = np.ones(self.data.shape[0]).astype(bool)

        if debug:
            print("inequality_list:", inequality_list)

        op_list = ["<=", ">=", "<", ">", "=="]
        # a > b > c <=> (a > b) & (b > c)
        # string begin with 2:, but i begin with 0
        for i, string in enumerate(inequality_list[2:]):
            if string in op_list:
                continue
            # [a, >, b]; the operator parses to itself
            this_inequality = inequality_list[i : i + 3]
            command = "".join(self._operand_to_command(s) for s in this_inequality)
            if debug:
                print("this_inequality:", this_inequality)
                print("command:", command)

            subsample = subsample & eval(command)  # pylint: disable=eval-used

        if debug:
            print("inequality_to_subsample_single end")

        return subsample

    def get_subsample_each_bin_by_name(
        self,
        names: str | list[str],
        *,
        bins: int = 10,
        title_ndigits: int = 2,
        return_edges: bool = False,
        list_shape: list[int] | None = None,
        range: tuple | None = None,  # pylint: disable=redefined-builtin
        subsample: str | np.ndarray | None = None,
    ) -> tuple[list, list] | tuple[list, list, list | np.ndarray]:
        """Return one bool subsample and one title per bin of the given name(s).

        Parameters
        ----------
        names : str or list of str
            The column(s) whose values are binned (length 1 or 2).
        bins : int, optional
            Number of bins, passed to the robust binned statistic.
            Default is 10.
        title_ndigits : int, optional
            Number of digits used to format bin edges in the titles.
            Default is 2.
        return_edges : bool, optional
            If True, also return the bin edges. Default is False.
        list_shape : list of int or None, optional
            Reshape subsample_each and title_each into this nested-list
            shape (see list_reshape). Default is None.
        range : tuple or None, optional
            Binning range; None lets the robust binned statistic choose.
            Default is None.
        subsample : str, ndarray or None, optional
            Base subsample every bin mask is intersected with. Default is
            None.

        Returns
        -------
        tuple
            (subsample_each, title_each), plus the bin edges when
            return_edges is True (one edge array for one name, a list of two
            for two names). subsample_each holds one bool mask per bin and
            title_each the matching titles, which look like
            '{label}: [e_min, e_max)'.

        Raises
        ------
        ValueError
            If more than two names are given.
        """

        title_each: list = []
        subsample_each: list = []

        names = string_to_list(names)
        subsample = self.get_subsample(subsample)

        edges: np.ndarray | list[np.ndarray]
        if len(names) == 1:
            x = self.get_data_by_name(names[0])

            _, edges, bin_index = binned_statistic_robust(
                x, x, statistic="count", bins=bins, range=range
            )

            for i in _range(1, len(edges)):
                # TODO: different format
                # TODO: drop min/max for first/latest bin
                title_each.append(
                    f"{self.get_label_by_name(names[0])}: [{edges[i - 1]:.{title_ndigits}f}, {edges[i]:.{title_ndigits}f})"
                )

                subsample_each.append(subsample & (bin_index == i))

            if list_shape is not None:
                title_each = list_reshape(title_each, list_shape)
                subsample_each = list_reshape(subsample_each, list_shape)

        elif len(names) == 2:
            x = self.get_data_by_name(names[0])
            y = self.get_data_by_name(names[1])

            _, x_edges, y_edges, bin_index = binned_statistic_2d_robust(
                x, y, x, statistic="count", bins=bins, range=range
            )

            for i in _range(1, len(x_edges)):
                for j in _range(1, len(y_edges)):
                    title_each.append(
                        f"{self.get_label_by_name(names[0])}: [{x_edges[i - 1]:.{title_ndigits}f}, {x_edges[i]:.{title_ndigits}f}), {self.get_label_by_name(names[1])}: [{y_edges[j - 1]:.{title_ndigits}f}, {y_edges[j]:.{title_ndigits}f})"
                    )
                    subsample_each.append(subsample & (bin_index[0] == i) & (bin_index[1] == j))

            # TODO: auto reshape according to bins
            if list_shape is not None:
                title_each = list_reshape(title_each, list_shape)
                subsample_each = list_reshape(subsample_each, list_shape)

            edges = [x_edges, y_edges]
        else:
            raise ValueError("can not handle more than two names")

        if return_edges:
            return subsample_each, title_each, edges
        return subsample_each, title_each

    def get_linear_combination_string(
        self,
        coefficients: np.ndarray,
        names: str | list[str],
        *,
        string_format: str = ".2f",
        with_unit: bool = True,
    ) -> str:
        """Format a linear combination of columns as a display string.

        Builds strings like '0.50 label_a - 1.20 label_b' from coefficients
        and names: the first coefficient is formatted as is, each following
        one as ' + ' or ' - ' and its absolute value, all with string_format.
        The labels are the columns' display labels; only the leading term's
        label follows with_unit (the following ones always carry their unit).

        Parameters
        ----------
        coefficients : array_like
            The coefficients, one per name.
        names : str or list of str
            The column names, in order.
        string_format : str, optional
            Format specification of the coefficients. Default is '.2f'.
        with_unit : bool, optional
            Whether the leading term's label carries its unit. Default is
            True.

        Returns
        -------
        str
            The formatted linear combination.
        """
        # TODO: constant term
        lc_str = f"{coefficients[0]:{string_format}} {self.get_label_by_name(names[0], with_unit=with_unit)}"
        for this_c, this_n in zip(coefficients[1:], names[1:]):
            sign = "+" if this_c > 0 else "-" if this_c < 0 else ""
            lc_str += f" {sign} {np.abs(this_c):{string_format}} {self.get_label_by_name(this_n)}"
        return lc_str

    def get_func_combination_string(
        self, names: str | list[str], func_name: str, *, with_unit: bool = True
    ) -> str:
        """Format a function of columns as a display string.

        Parameters
        ----------
        names : str or list of str
            The column names, in order.
        func_name : str
            The function name shown in front of the parentheses.
        with_unit : bool, optional
            Whether the display labels carry their unit. Default is True.

        Returns
        -------
        str
            '{func_name}({label_1}, {label_2}, ...)', built from the display
            labels of names.
        """
        return f"{func_name}({', '.join([self.get_label_by_name(name, with_unit=with_unit) for name in names])})"

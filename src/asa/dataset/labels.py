'''Label containers and helpers for dataset display labels.

Provides Labels, a dict-like container of per-column display labels and
unit label strings, and _get_label_by_name, the shared helper that resolves
a column name (including '{op}@{name}' transformed names) to its display
label.
'''

from __future__ import annotations

from collections.abc import ItemsView, KeysView, ValuesView

OP_MAP_LABEL: dict[str, str] = {'log10': r'$\log$', 'square': ''}


class Labels:
    '''Dict-like container for column display labels and unit label strings.'''

    OP_MAP_LABEL = OP_MAP_LABEL

    def __init__(self,
                 labels: dict[str, str] | None = None,
                 units: dict[str, str] | None = None) -> None:
        '''
        Initialize the container.

        labels: dict or None
            Mapping of column name to display label.

        units: dict or None
            Mapping of column name to unit display string; stored as
            self.unit_labels (display strings, not astropy units).
        '''
        self.labels: dict[str, str] = labels if labels is not None else {}
        self.unit_labels: dict[str, str] = units if units is not None else {}

    def __getitem__(self, key: str) -> str:
        '''Return the display label of a name (plain dict access).'''
        return self.labels[key]

    def __setitem__(self, key: str, value: str) -> None:
        '''Set the display label of a name.'''
        self.labels[key] = value

    def get(self, name: str, with_unit: bool = True, op_bracket: str = '{label}') -> str:
        '''
        Return the display label for a column name.

        with_unit: bool
            If True (default), append the unit label of the name ('{op}@'
            prefix stripped) when one is declared.

        op_bracket: str
            Format for the bracketed part of '{op}@{name}' labels; with the
            default '{label}', 'log10@x' renders as '$\\log$[label of x]'.

        Unlabeled names fall back to the name itself.
        '''

        if with_unit:
            if '@' in name:
                _, _name = name.split('@')
            else:
                _name = name
            unit_label = self.unit_labels.get(_name, '')
        else:
            unit_label = ''

        return _get_label_by_name(name,
                                  self.labels,
                                  unit_label,
                                  op_bracket=op_bracket,
                                  op_map_label=self.OP_MAP_LABEL)

    def keys(self) -> KeysView[str]:
        '''Return the keys of the underlying labels dict.'''
        return self.labels.keys()

    def values(self) -> ValuesView[str]:
        '''Return the values of the underlying labels dict.'''
        return self.labels.values()

    def items(self) -> ItemsView[str, str]:
        '''Return the items of the underlying labels dict.'''
        return self.labels.items()


def _get_label_by_name(name: str,
                       labels: dict[str, str],
                       unit_label: str,
                       space_before_unit: bool = True,
                       op_bracket: str = '{label}',
                       op_map_label: dict[str, str] | None = None) -> str:
    '''
    Resolve a column name to its display label.

    name: str
        A plain column name or a '{op}@{name}' transformed name.

    labels: dict
        Mapping of column name to display label; missing entries fall back
        to the name itself. An exact match of the full name (including any
        '{op}@' prefix) wins directly.

    unit_label: str
        Unit label to append, after a space when space_before_unit is True
        and the label is non-empty.

    space_before_unit: bool
        Whether to insert a space between label and unit label.

    op_bracket: str
        Format string for the bracketed part of transformed labels; the
        '{label}' placeholder is replaced by the base label.

    op_map_label: dict or None
        Mapping of op to label prefix; defaults to OP_MAP_LABEL.

    For '{op}@{name}', returns the op label, the base label formatted with
    op_bracket, and the unit label. The result is stripped.
    '''

    if op_map_label is None:
        op_map_label = OP_MAP_LABEL

    if space_before_unit and (unit_label != ''):
        unit_label = f' {unit_label}'

    if name in labels:
        return labels[name] + unit_label
    if '@' in name:
        op, name = name.split('@')
        label = OP_MAP_LABEL[op] + op_bracket.format(
            label=labels.get(name, name)) + unit_label
    else:
        label = labels.get(name, name) + unit_label
    return label.strip()

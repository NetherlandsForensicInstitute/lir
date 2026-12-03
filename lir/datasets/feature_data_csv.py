import csv
import io
import itertools
import logging
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import IO, Any

import numpy as np
import requests
from requests_cache import CachedSession

from lir.config.base import ConfigAttribute, ConfigValue, check_is_empty, config_parser, pop_field
from lir.data.io import search_path
from lir.data.models import DataProvider, FeatureData
from lir.splitting_strategies import RoleAssignment
from lir.util import check_is_enum_option, check_type


LOG = logging.getLogger(__name__)


class ParseError(ValueError):
    """
    Exception to be raised on parse errors.

    This happens when an input file is malformed or contains invalid input.
    """


@dataclass
class DataField:
    """A data field for parsing a CSV file into an :class:`~lir.InstanceData` object."""

    field_name: str
    """The attribute name in the ``InstanceData`` object."""

    column_names: list[str]
    """The associated column names in the CSV file."""

    validate_cell: Callable[[str], Any] = str
    """A validation function for parsing column values."""

    def _get_validated_value(self, row: dict[str, str], column_name: str) -> Any:
        value = row.pop(column_name)
        try:
            return self.validate_cell(value)
        except (ValueError, TypeError) as e:
            raise ParseError(f'failed to parse {value} for column {column_name}: {e}') from e

    def parse_from_row(self, row: dict[str, str]) -> Any:
        """
        Parse a row into a field value.

        Parameters
        ----------
        row : dict[str, str]
            A row from the CSV file.

        Returns
        -------
        Any
            The parsed value, either a single value (int, float, str), or a list of values.
        """
        if len(self.column_names) == 1:
            return self._get_validated_value(row, self.column_names[0])
        else:
            return [self._get_validated_value(row, column_name) for column_name in self.column_names]


class ImplicitFeaturesField(DataField):
    """
    A features field for parsing a CSV file into an :class:`~lir.InstanceData` object.

    This field does not require feature columns to be specified explicitly, but assumes all columns not otherwise
    assigned to hold feature values.
    """

    def __init__(self) -> None:
        super().__init__('features', [], float)

    def parse_from_row(self, row: dict[str, str]) -> list[float]:
        """
        Parse a row into feature values.

        Parameters
        ----------
        row : dict[str, str]
            A row from the CSV file.

        Returns
        -------
        list[float]
            The feature values.
        """
        if not self.column_names:
            self.column_names = list(row.keys())

        return super().parse_from_row(row)


class ExtraField(DataField):  # numpydoc ignore=PR01
    """Extra field for CSV parsing."""

    def __init__(self, field_name: str, column_name: str, validate_cell: Callable[[str], Any]) -> None:
        super().__init__(field_name, [column_name], validate_cell)

    @property
    def column_name(self) -> str:  # numpydoc ignore=RT01
        """Return column name."""
        return self.column_names[0]


def _open_file(url: str | Path) -> IO:
    if isinstance(url, str) and ':' in url:
        response = requests.Session().get(url, stream=True)
        fp = io.StringIO(response.text)
        return fp
    else:
        full_path = search_path(url)
        return open(full_path, 'r')


class FeatureDataCsvParser(DataProvider):
    """
    Parse a CSV file into an :class:`~lir.InstanceData` object.

    The CSV contents can be a URL, a file path, or a function with no arguments that returns a data stream.

    The parsed :class:`~lir.FeatureData` object gets a ``feature_names`` attribute, set from the column names of the
    feature columns: from ``feature_columns`` when it is specified, or from the names of all columns not otherwise
    designated when it is not.

    Parameters
    ----------
    file : Callable[[], IO] | str | Path
        Reference to the contents of a CSV file.
    source_id_column : str | list[str] | None
        Column name(s) containing source identifiers (each source has a unique string identifier).
    hypothesis_column : str | None
        Column name containing hypothesis labels (value 0 for H2 or 1 for H1).
    label_column : str | None
        Deprecated alias for `hypothesis_column`.
    feature_columns : str | list[str] | None
        Column names containing numerical feature values. If not specified, all columns not otherwise designated are
        interpreted as feature columns.
    instance_id_column : str | None
        Column name containing instance identifiers.
    role_assignment_column : str | None
        Column name containing predefined roles (value 'train' for training or 'test' for test).
    fold_assignment_column : str | None
        Column name containing predefined fold assignments (each fold has a unique string identifier).
    extra_fields : list[ExtraField] | None
        Optional extra fields to parse from each row. Each entry is either the name of a column to copy as-is, or a
        mapping with the keys `column` (the column name, required), `name` (the field name on the resulting instance
        data, defaults to the column name) and `cell_type` (`'int'`, `'float'` or `'str'`, defaults to `'str'`).
        The extra fields are available as attributes on the resulting :class:`~lir.InstanceData` objects.
    ignore_columns : list[str] | None
        Column names ignored when extracting features. This attribute is ignored if `feature_columns` is available.
    head : int | None
        Maximum number of rows to read from the source.
    message_prefix : str | None
        Prefix added to parser log and error messages.
    continue_on_error : bool
        If True, a row will be dropped if a parse error occurs. Otherwise, parsing will be aborted.

    Examples
    --------
    Assume a CSV file containing two features and source identifiers:

    .. code-block:: text

        source_id,feature1,feature2,feature3,name_of_an_irrelevant_column
        0,1,10,1,sherlock
        0,1,11,1,holmes
        1,20,30,1,irene
        1,18,32,3,adler
        2,5,10,8,professor
        2,1,11,8,moriarty

    This file can be parsed using the following YAML configuration:

    .. code-block:: yaml

        data:
          provider:
            method: parse_features_from_csv_file
            file: path/to/file.csv
            source_id_column: source_id
            ignore_columns:
              - name_of_an_irrelevant_column

    .. code-block:: yaml

        data:
          provider:
            method: parse_features_from_csv_url
            url: https://raw.githubusercontent.com/NetherlandsForensicInstitute/elemental_composition_glass/refs/heads/main/training.csv
            source_id_column: Item
            ignore_columns:
              - id
              - Piece

    Extra fields are parsed into additional attributes on the resulting instance data. This is useful to keep
    related metadata, such as an instance identifier or a category label, available alongside the features. Each
    entry in `extra_fields` is either the name of a column to copy as-is, or a mapping with the keys `column`, `name`
    and `cell_type`:

    .. code-block:: yaml

        data:
          provider:
            method: parse_features_from_csv_file
            file: path/to/file.csv
            source_id_column: source_id
            feature_columns:
              - feature1
              - feature2
            extra_fields:
              - note                     # field `note`, copied as a string
              - column: weight           # column `weight` ...
                name: my_weight          # ... becomes field `my_weight` ...
                cell_type: int           # ... with integer values

    The resulting instance data has extra fields `note` and `my_weight` in addition to the standard fields
    `hypothesis`, `source_ids` and `features`:

    .. code-block:: python

        instances = parser.get_instances()
        print(instances.note)       # e.g. ['sherlock', 'holmes', ...]
        print(instances.my_weight)  # e.g. [10, 12, ...]
    """

    def __init__(
        self,
        file: Callable[[], IO] | str | Path,
        /,
        *,
        source_id_column: str | list[str] | None = None,
        hypothesis_column: str | None = None,
        label_column: str | None = None,
        feature_columns: str | list[str] | None = None,
        instance_id_column: str | None = None,
        role_assignment_column: str | None = None,
        fold_assignment_column: str | None = None,
        extra_fields: list[ExtraField] | None = None,
        ignore_columns: list[str] | None = None,
        head: int | None = None,
        message_prefix: str | None = None,
        continue_on_error: bool = False,
    ):
        if callable(file):
            self._open_file_fn = file
            self._message_prefix = message_prefix or ''
        else:
            self._open_file_fn = partial(_open_file, file)
            self._message_prefix = message_prefix if message_prefix is not None else f'{file}: '

        self.data_fields: list[DataField] = []

        if isinstance(source_id_column, str):
            self.data_fields.append(DataField('source_ids', [source_id_column]))
        elif isinstance(source_id_column, list):
            if len(source_id_column) > 2:
                raise ValueError(f'the number of source id columns can be at most 2; found: {len(source_id_column)}')
            self.data_fields.append(DataField('source_ids', source_id_column))
        elif source_id_column is not None:
            raise ValueError(f'the source id column should be a string or a list; found: {type(source_id_column)}')

        if label_column:
            warnings.warn(
                '`label_column` is deprecated and will be removed in the future; use `hypothesis_column` instead',
                stacklevel=2,
            )
            if hypothesis_column:
                raise ValueError(
                    '`label_column` and `hypothesis_column` are both used; please use only `hypothesis_column`'
                )
            hypothesis_column = label_column

        if hypothesis_column:
            self.data_fields.append(DataField('hypothesis', [hypothesis_column], int))
        if instance_id_column:
            self.data_fields.append(DataField('instance_ids', [instance_id_column]))
        if role_assignment_column:
            self.data_fields.append(
                DataField('role_assignments', [role_assignment_column], partial(check_is_enum_option, RoleAssignment))
            )
        if fold_assignment_column:
            self.data_fields.append(DataField('fold_assignments', [fold_assignment_column]))
        self.data_fields.extend(extra_fields or [])
        self.ignore_columns: list[str] = ignore_columns or []
        self._head = head
        self.continue_on_error = continue_on_error

        # kept as attribute, because the column names of implicit features are only known after parsing the first row
        self._features_field: DataField = (
            DataField('features', feature_columns, float)
            if isinstance(feature_columns, list)
            else ImplicitFeaturesField()
        )
        self.data_fields.append(self._features_field)

    def _parse_row(self, row: dict[str, str]) -> dict[str, str | list[str] | int | float | list[float]]:
        fields: dict[str, str | list[str] | int | float | list[float]] = {}

        for column_name in self.ignore_columns:
            row.pop(column_name)
        for field in self.data_fields:
            fields[field.field_name] = field.parse_from_row(row)
        return fields

    def _parse_file(self, fp: IO) -> FeatureData:
        # initialize the reader
        reader = csv.DictReader(fp)
        if reader.fieldnames is None:
            raise ParseError(f'{self._message_prefix}empty file')

        # identify the non feature columns
        columns_with_explicit_role = [
            (field.field_name, column) for field in self.data_fields for column in field.column_names
        ] + [('ignore_columns', column_name) for column_name in self.ignore_columns]

        # check if all required columns exist in the csv file
        for name, value in columns_with_explicit_role:
            if value is not None and value not in reader.fieldnames:
                raise ParseError(
                    f'{self._message_prefix}{name} specified as `{value}`, but it is not present in the csv file'
                )

        # initialize the result values
        all_instances: dict[str, list[Any]] = {}

        # read the file, row by row
        n_instances = 0
        for row in itertools.islice(reader, self._head):
            try:
                fields = self._parse_row(row)
                if not all_instances:
                    for key in fields:
                        all_instances[key] = []
                for k, v in fields.items():
                    all_instances[k].append(v)

                n_instances += 1
            except ParseError as e:
                if self.continue_on_error:
                    LOG.info(f'{self._message_prefix}line {reader.line_num}: parsing failed: {e}')
                else:
                    raise ParseError(f'{self._message_prefix}line {reader.line_num}: parsing failed: {e}')

        if not all_instances:
            return FeatureData(features=np.zeros((0, 1)))

        if self._head is not None and n_instances < self._head:
            LOG.warning(f'input file has too few rows; expected: {self._head}; found: {n_instances}')

        # finalize the data
        instances: dict[str, Any] = {k: np.array(v) for k, v in all_instances.items()}
        if self._features_field.column_names:
            instances['feature_names'] = list(self._features_field.column_names)

        return FeatureData(**instances)  # type: ignore

    def get_instances(self) -> FeatureData:
        """
        Retrieve FeatureData instances.

        Returns
        -------
        FeatureData
            FeatureData object parsed from the source.
        """
        LOG.debug(f'{self._message_prefix}parsing CSV file')
        with self._open_file_fn() as f:
            return self._parse_file(f)


def _parse_cell_type(value: str) -> Callable[[str], Any]:
    try:
        return {
            'int': int,
            'float': float,
            'str': str,
        }[value]
    except KeyError:
        raise ValueError(f'unknown cell type: {value}')


def _parse_extra_field(config: ConfigValue) -> ExtraField:
    """
    Parse an extra field configuration into an ExtraField object.

    The configuration can be:
     - a string: the column name and field name are assumed to be the same, and the cell type defaults to str.
     - a dictionary: it must contain the key 'column' and may optionally contain 'name' and 'cell_type'.

    Parameters
    ----------
    config : ConfigValue
        Configuration for the extra field.

    Returns
    -------
    ExtraField
        Parsed ExtraField object.
    """
    if isinstance(config.value, str):
        # If config is a string, we assume that the column name and the field name are the same (namely 'config').
        return ExtraField(config.value, config.value, str)

    if isinstance(config.value, dict):
        # If config is a dictionary, we expect it to contain the keys 'column'.
        column_name = pop_field(config, 'column', required=True, validate=str)

        # The field_name is optional; if not provided, we use the column name as the field name.
        field_name = pop_field(config, 'name', default=column_name)

        # The cell_type is also optional; if not provided, we default to str.
        cell_type = pop_field(config, 'cell_type', validate=_parse_cell_type, default=str)

        check_is_empty(config)

        return ExtraField(field_name, column_name, cell_type)

    raise ValueError(f'Extra field expected str or dict, but got {type(config.value)} ')


def _parse_extra_fields(config: ConfigValue) -> list[ExtraField]:
    extra_fields_config = pop_field(config, 'extra_fields', required=False)
    if extra_fields_config:
        items = check_type(list, extra_fields_config.value)
        return [_parse_extra_field(field_config) for field_config in items]
    else:
        return []


_feature_data_csv_attributes = [
    ConfigAttribute('source_id_column', str | list[str], required=False),
    ConfigAttribute('hypothesis_column', str, required=False),
    ConfigAttribute('label_column', str, required=False, obsolete=True),
    ConfigAttribute('feature_columns', str | list[str], required=False),
    ConfigAttribute('instance_id_column', str, required=False),
    ConfigAttribute('role_assignment_column', str, required=False),
    ConfigAttribute('fold_assignment_column', str, required=False),
    ConfigAttribute('extra_fields', list[dict], required=False),
    ConfigAttribute('head', int, required=False),
    ConfigAttribute('message_prefix', str, required=False),
    ConfigAttribute('continue_on_error', bool, required=False),
]


@config_parser(
    attributes=[
        ConfigAttribute('cache', dict, required=False),
        ConfigAttribute('use_cache', bool, required=False),
        ConfigAttribute('url', str, required=True),
    ]
    + _feature_data_csv_attributes
)
def feature_data_csv_http_parser(config: ConfigValue, output_dir: Path) -> FeatureDataCsvParser:
    """
    Initialize the CSV parser that reads data from a URL.

    Arguments:
    - use_cache: boolean (optional, default False, unless ``cache`` is provided) indicating whether to cache retrieved
      data
    - cache: dict (optional) with cache arguments

    See the documentation of :class:`requests_cache.CachedSession` for the use of caching. The value of ``cache`` is
    passed directly to ``requests_cache.CachedSession.__init__()``.

    Other arguments are passed directly to `FeatureDataCsvParser`.

    Parameters
    ----------
    config : ConfigValue
        Configuration mapping used to construct this component.
    output_dir : Path
        Directory where generated outputs are written.

    Returns
    -------
    FeatureDataCsvParser
        CSV parser configured to read data from the URL given in the configuration.
    """
    cache_config = pop_field(config, 'cache', required=False, unwrap=True, validate_type=dict)
    use_cache = pop_field(config, 'use_cache', default=cache_config is not None, validate_type=bool)

    session: requests.Session
    if use_cache:
        session = CachedSession(**cache_config)
        LOG.debug(f'using HTTP cache: {session}')
    else:
        session = requests.Session()

    url = pop_field(config, 'url', validate_type=str)

    def open_url() -> IO:
        response = session.get(url, stream=True)
        fp = io.StringIO(response.text)
        return fp

    extra_fields = _parse_extra_fields(config)
    return FeatureDataCsvParser(open_url, **config.as_dict(), extra_fields=extra_fields, message_prefix=f'{url}: ')


@config_parser(
    attributes=[
        ConfigAttribute('file', str, required=True),
    ]
    + _feature_data_csv_attributes
)
def feature_data_csv_file_parser(config: ConfigValue, output_dir: Path) -> FeatureDataCsvParser:
    """
    Initialize the CSV parser that reads data from a file.

    Parameters
    ----------
    config : ConfigValue
        Configuration mapping used to construct this component.
    output_dir : Path
        Directory where generated outputs are written.

    Returns
    -------
    FeatureDataCsvParser
        CSV parser configured to read data from the file given in the configuration.
    """
    file = Path(pop_field(config, 'file', validate=Path))
    extra_fields = _parse_extra_fields(config)
    return FeatureDataCsvParser(file, **config.as_dict(), extra_fields=extra_fields)

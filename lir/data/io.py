import csv
import logging
import sys
from itertools import chain
from pathlib import Path

import numpy as np


LOG = logging.getLogger(__name__)


class DataFileBuilderCsv:
    """
    DataFileBuilderCsv Class.

    This class adds convenience methods to write data to an output CSV file.

    Parameters
    ----------
    path : Path
        Filesystem path used by this operation.
    write_mode : str
        File mode used when writing output data.
    write_header : bool | None
        Whether to write a header row before data rows.
    """

    def __init__(self, path: Path, write_mode: str = 'w', write_header: bool | None = None):
        self.path = path
        self.write_mode = write_mode
        self.write_header = write_header
        self._all_headers: list[str] = []
        self._all_data: list[np.ndarray] = []

    @staticmethod
    def _get_headers(prefix: str, dimensions: list[int | list[str]]) -> list[str]:
        """
        Generate a one-dimensional list of headers for multi-dimensional data.

        The length of the returned list is equal to the product of the dimensions.

        The value of each element corresponds to the coordinates in the data.

        The values of `dimensions` may be a mixture of `int` and `list[str]` types. If any value is an `int`, it is the
        length of the dimension. If it is `list[str]`, it is a meaningful header for the dimension and its length is
        equal to the size of the dimension.

        Parameters
        ----------
        prefix : str
            Prefix used when generating column names.
        dimensions : list[int | list[str]]
            Number of feature dimensions to include in the header.

        Returns
        -------
        list[str]
            Flattened list of generated header names.
        """
        full_shape = [d if isinstance(d, int) else len(d) for d in dimensions]
        full_header = np.full(shape=full_shape, fill_value=prefix)

        for dim, size in enumerate(full_shape):
            # initialize the axis header
            shape = [size if dim == i else 1 for i in range(len(dimensions))]

            # build the axis header
            if isinstance(dimensions[dim], int):
                if size == 1:
                    header_indexes = np.full(shape=shape, fill_value='')
                else:
                    text_width = np.floor(np.log10(size - 1)) + 1
                    header_indexes = np.char.mod(f'.%0{text_width}d', np.arange(size)).reshape(*shape)
            else:
                header_indexes = np.array(dimensions[dim]).reshape(*shape)

            # extend the index header to all dimensions
            for broadcast_dimension, broadcast_size in enumerate(full_shape):
                if broadcast_dimension != dim:
                    header_indexes = np.repeat(header_indexes, broadcast_size, axis=broadcast_dimension)

            # append to the full header
            full_header = np.char.add(full_header, header_indexes)

        return list(full_header.reshape(np.prod(full_shape)))

    def add_column(
        self, data: np.ndarray, header_prefix: str = '', dimension_headers: dict[int, list[str]] | None = None
    ) -> None:
        """
        Append data and corresponding headers to `self._all_data` and `self._all_headers`.

        The data argument is an arbitrary numpy array. Its first dimension are the rows. Any other dimension will be
        columns in the CSV output.

        Parameters
        ----------
        data : np.ndarray
            Data object to be written or transformed.
        header_prefix : str
            Prefix used for generated header names.
        dimension_headers : dict[int, list[str]] | None
            Optional explicit names for feature dimensions. Because dimension 0 corresponds to rows, it should have
            no headers.
        """
        dimension_headers = dimension_headers or {}

        if len(data.shape) < 2:
            data = data.reshape(-1, 1)

        for dim, header in dimension_headers.items():
            if dim == 0 or dim >= len(data.shape):
                raise ValueError(f'dimension index out of bounds: {dim}')
            if len(header) != data.shape[dim]:
                raise ValueError(
                    f'the header size does not match the number of columns: {len(header)} != {data.shape[dim]}'
                )

        dimensions = [dimension_headers.get(dim + 1, size) for dim, size in enumerate(data.shape[1:])]
        self._all_headers.extend(self._get_headers(header_prefix or '', dimensions))

        if len(data.shape) != 2:
            data = data.reshape(data.shape[0], -1)

        self._all_data.append(data)

    def add_feature_columns(
        self, features: np.ndarray, header_prefix: str, feature_names: list[str] | None = None
    ) -> None:
        """
        Append feature data and corresponding headers to `self._all_data` and `self._all_headers`.

        If feature names are available, the column headers are ``prefix.name``, e.g. ``features.K39``. For
        higher-dimensional features (e.g. paired data), the features are also numbered by their other dimensions, e.g.
        ``prefix.0.name``, where ``0`` is the index within the pair. Otherwise, columns are numbered as
        ``prefix.index``, e.g. ``features.0``; a single column is named ``prefix`` without an index.

        Parameters
        ----------
        features : np.ndarray
            Feature data to be written, with one row per instance. Must have at least two dimensions, because the
            first dimension corresponds to the rows.
        header_prefix : str
            Prefix used for generated header names, typically the name of the pipeline step.
        feature_names : list[str] | None
            Optional names of the features, one per value along the last dimension of `features`.
        """
        if feature_names is None:
            self.add_column(features, header_prefix)
        else:
            last_dim = features.ndim - 1
            self.add_column(features, header_prefix, {last_dim: [f'.{name}' for name in feature_names]})

    def write(self) -> None:
        """Write data to CSV file."""
        LOG.info(f'writing CSV file: {self.path}')
        self.path.parent.mkdir(exist_ok=True, parents=True)

        write_header = self.write_header
        if write_header is None:
            write_header = self.write_mode == 'w' or not self.path.exists()

        with open(self.path, self.write_mode, newline='') as f:
            writer = csv.writer(f)

            if write_header:
                writer.writerow(self._all_headers)

            for row in zip(*self._all_data, strict=True):
                writer.writerow(chain(*row))


def search_path(path: Path | str) -> Path:
    """
    Search the python path for a file.

    If `path` is absolute, it is normalized by `Path.resolve()` and returned.

    If `path` is relative, the file is searched in `sys.path`. The path is interpreted as relative to `sys.path`
    elements one by one, and if it exists, it is normalized by `Path.resolve()` and returned.

    If the file is not found, it is normalized and made absolute by `Path.resolve()` and returned.

    Parameters
    ----------
    path : Path | str
        Filesystem path used by this operation.

    Returns
    -------
    Path
        Absolute path to the resolved file location.
    """
    if isinstance(path, str):
        path = Path(path)

    if path.is_absolute():
        return path.resolve()

    for search_path_element in sys.path:
        full_path = Path(search_path_element) / path
        if full_path.exists():
            return full_path.resolve()

    return path.resolve()

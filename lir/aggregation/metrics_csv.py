import csv
import logging
from collections import OrderedDict
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import IO, Any

from lir.aggregation.base import Aggregation, AggregationData
from lir.config.base import ConfigAttribute, ConfigValue, check_is_empty, config_parser
from lir.config.metrics import parse_metrics
from lir.metrics import MetricType


LOG = logging.getLogger(__name__)


class WriteMetricsToCsv(Aggregation):
    """
    Helper class to write aggregated results to CSV file.

    Usage example in YAML:

    .. code-block:: yaml

        output:
          - method: metrics
            columns:
              - cllr
              - name: cllr_weighted
                method: cllr
                h1_weight: 0.8

    Parameters
    ----------
    path : Path
        The path to the CSV file where the metrics will be written.
    columns : Mapping[str, Callable]
        A mapping of column names to metric functions that compute the values for those columns.
    """

    def __init__(self, path: Path | str, columns: Mapping[str, Callable]):
        self.path = Path(path)
        self._files: dict[Path, tuple[IO[Any], csv.DictWriter]] = {}
        self.columns = columns

    @staticmethod
    def _safe_call(fn: Callable, message: str) -> Any:
        try:
            return fn()
        except Exception as e:
            LOG.warning(f'{message}: {e}')
            return ''

    def _path_for_data(self, data: AggregationData) -> Path:
        path = self.path
        if data.category_prefix:
            path = path.with_name(f'{data.category_prefix}_{path.name}')
        return data.resolve_path_for_experiment(path)

    def report(self, data: AggregationData) -> None:
        """
        Write the metrics to CSV.

        When called from a :class:`~lir.aggregation.SubsetAggregation`, the CSV file name is prefixed with the category
        field name, so categorized metrics are written to a separate file (e.g. ``Type1_metrics.csv``).

        Parameters
        ----------
        data : AggregationData
            The aggregated data for which to compute and write the metrics.
        """
        columns = [
            (key, self._safe_call(partial(metric, data.llrdata), f'calculating metric {key} failed'))
            for key, metric in self.columns.items()
        ]
        metrics = []
        for name, value in columns:
            if isinstance(value, (list, tuple)):
                for index, metric_value in enumerate(value):
                    metrics.append((f'{name}_{index}', str(metric_value)))
            else:
                metrics.append((name, str(value)))

        results = OrderedDict([(k, str(v)) for k, v in data.parameters.items()] + metrics)

        path = self._path_for_data(data)
        if path not in self._files:
            path.parent.mkdir(parents=True, exist_ok=True)
            file_handle: IO[Any] = open(path, 'w', newline='')  # noqa: SIM115
            writer = csv.DictWriter(file_handle, fieldnames=results.keys())
            writer.writeheader()
            self._files[path] = (file_handle, writer)
        file_handle, writer = self._files[path]
        writer.writerow(results)
        file_handle.flush()

    def close(self) -> None:
        """Ensure all CSV files are properly closed after writing."""
        for file, _ in self._files.values():
            file.close()
        self._files.clear()


@config_parser(
    attributes=[
        ConfigAttribute('columns', list[MetricType], required=True),
    ]
)
def parse(config: ConfigValue, output_dir: Path) -> WriteMetricsToCsv:
    """
    Corresponding registry function to leverage CSV Writer class to write results to disk.

    Parameters
    ----------
    config : ConfigValue
        The configuration dictionary for the metrics CSV.
    output_dir : Path
        The directory where the metrics CSV will be saved.

    Returns
    -------
    WriteMetricsToCsv
        An instance of the WriteMetricsToCsv class configured to write metrics to a CSV file.
    """
    columns = parse_metrics(config.pop('columns', default=['cllr', 'cllr_min']), output_dir)

    check_is_empty(config)
    return WriteMetricsToCsv('metrics.csv', columns)

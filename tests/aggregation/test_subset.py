import csv
import tempfile
from pathlib import Path

import numpy as np

from lir import metrics, registry
from lir.aggregation import Aggregation, AggregationData, AggregationLevel, SubsetAggregation, WriteMetricsToCsv
from lir.data.models import LLRData
from lir.lrsystems.binary_lrsystem import BinaryLRSystem
from lir.transform import Identity


def test_subset_aggregation():
    class MyAggregation(Aggregation):
        def report(self, data: AggregationData) -> None:
            assert len(data.llrdata) == len(llrs) / 2, 'number of LLRs within a category'
            assert np.all(data.llrdata.llrs == data.llrdata.llrs[0]), (
                'LLRs of the same category must have the same value'
            )

    llrs = LLRData(features=np.arange(2).repeat(10).reshape((20, 1)), category=np.arange(2).repeat(10))
    aggregation = SubsetAggregation(aggregation_method=MyAggregation(), category_field='category')
    with tempfile.TemporaryDirectory() as experiment_output_dir:
        aggregation.report(
            AggregationData(
                run_name='testrun',
                llrdata=llrs,
                lrsystem=BinaryLRSystem(pipeline=Identity()),
                parameters={},
                experiment_output_dir=Path(experiment_output_dir),
                run_output_dir=Path(experiment_output_dir),
            )
        )


def test_subset_aggregation_registry():
    assert registry.get('output.by_category')


def _make_data(experiment_output_dir: Path) -> AggregationData:
    llrs = LLRData(
        features=np.array([[0.0], [1.0], [0.5], [2.0]]),
        hypothesis=np.array([1, 0, 1, 0]),
    ).replace(Type1=np.array(['XXX', 'XXX', 'YYY', 'YYY']))
    return AggregationData(
        run_name='testrun',
        llrdata=llrs,
        lrsystem=BinaryLRSystem(pipeline=Identity()),
        parameters={},
        experiment_output_dir=experiment_output_dir,
        run_output_dir=experiment_output_dir / 'testrun',
    )


def test_subset_aggregation_experiment_level_output_dirs(tmp_path: Path):
    class MyAggregation(Aggregation):
        def __init__(self) -> None:
            self.received_dirs: list[tuple[str, Path, Path]] = []

        def report(self, data: AggregationData) -> None:
            self.received_dirs.append((data.parameters['Type1'], data.experiment_output_dir, data.run_output_dir))

    data = _make_data(tmp_path)
    aggregation = MyAggregation()
    SubsetAggregation(aggregation_method=aggregation, category_field='Type1').report(data)

    # by default, the category subsets are aggregated at the experiment level: the experiment output directory is a
    # subdirectory of the experiment output directory, and the run output directory is unique per category
    assert aggregation.received_dirs == [
        ('XXX', tmp_path / 'Type1', tmp_path / 'testrun' / 'Type1=XXX'),
        ('YYY', tmp_path / 'Type1', tmp_path / 'testrun' / 'Type1=YYY'),
    ]


def test_subset_aggregation_run_level_output_dirs(tmp_path: Path):
    class MyAggregation(Aggregation):
        def __init__(self) -> None:
            self.received_dirs: list[tuple[str, Path, Path]] = []

        def report(self, data: AggregationData) -> None:
            self.received_dirs.append((data.parameters['Type1'], data.experiment_output_dir, data.run_output_dir))

    data = _make_data(tmp_path)
    aggregation = MyAggregation()
    SubsetAggregation(
        aggregation_method=aggregation, category_field='Type1', aggregation_level=AggregationLevel.RUN
    ).report(data)

    # at the run level, the category subsets are aggregated within the run output directory
    assert aggregation.received_dirs == [
        ('XXX', tmp_path / 'testrun' / 'Type1', tmp_path / 'testrun' / 'Type1=XXX'),
        ('YYY', tmp_path / 'testrun' / 'Type1', tmp_path / 'testrun' / 'Type1=YYY'),
    ]


def test_subset_aggregation_metrics_csv_writes_category_file(tmp_path: Path):
    data = _make_data(tmp_path)

    top_level_metrics = WriteMetricsToCsv('metrics.csv', {'cllr': metrics.cllr})
    subset_metrics = WriteMetricsToCsv('metrics.csv', {'cllr': metrics.cllr})
    subset_aggregation = SubsetAggregation(aggregation_method=subset_metrics, category_field='Type1')

    try:
        top_level_metrics.report(data)
        subset_aggregation.report(data)
    finally:
        top_level_metrics.close()
        subset_aggregation.close()

    # the top-level metrics are written to the experiment output directory
    with open(tmp_path / 'metrics.csv') as f:
        top_level_rows = list(csv.DictReader(f))
    assert len(top_level_rows) == 1
    assert set(top_level_rows[0]) == {'cllr'}

    # the category metrics are written to a subdirectory named after the category field
    with open(tmp_path / 'Type1' / 'metrics.csv') as f:
        category_rows = list(csv.DictReader(f))
    assert [row['Type1'] for row in category_rows] == ['XXX', 'YYY']
    assert all('cllr' in row for row in category_rows)

    assert not (tmp_path / 'testrun' / 'Type1=XXX' / 'metrics.csv').exists()
    assert not (tmp_path / 'testrun' / 'Type1=YYY' / 'metrics.csv').exists()


def test_subset_aggregation_metrics_csv_run_level_writes_category_file(tmp_path: Path):
    data = _make_data(tmp_path)

    subset_metrics = WriteMetricsToCsv('metrics.csv', {'cllr': metrics.cllr})
    subset_aggregation = SubsetAggregation(
        aggregation_method=subset_metrics, category_field='Type1', aggregation_level=AggregationLevel.RUN
    )

    try:
        subset_aggregation.report(data)
    finally:
        subset_aggregation.close()

    # at the run level, the category metrics are written to a subdirectory of the run output directory
    assert not (tmp_path / 'Type1' / 'metrics.csv').exists()
    with open(tmp_path / 'testrun' / 'Type1' / 'metrics.csv') as f:
        category_rows = list(csv.DictReader(f))
    assert [row['Type1'] for row in category_rows] == ['XXX', 'YYY']
    assert all('cllr' in row for row in category_rows)

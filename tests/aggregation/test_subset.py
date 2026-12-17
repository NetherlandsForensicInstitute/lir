import csv
import tempfile
from pathlib import Path

import numpy as np

from lir import metrics, registry
from lir.aggregation import Aggregation, AggregationData, SubsetAggregation, WriteMetricsToCsv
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


def test_subset_aggregation_metrics_csv_writes_category_prefixed_file(tmp_path: Path):
    llrs = LLRData(
        features=np.array([[0.0], [1.0], [0.5], [2.0]]),
        hypothesis=np.array([1, 0, 1, 0]),
    ).replace(Type1=np.array(['XXX', 'XXX', 'YYY', 'YYY']))
    data = AggregationData(
        run_name='testrun',
        llrdata=llrs,
        lrsystem=BinaryLRSystem(pipeline=Identity()),
        parameters={},
        experiment_output_dir=tmp_path,
        run_output_dir=tmp_path,
    )

    top_level_metrics = WriteMetricsToCsv('metrics.csv', {'cllr': metrics.cllr})
    subset_metrics = WriteMetricsToCsv('metrics.csv', {'cllr': metrics.cllr})
    subset_aggregation = SubsetAggregation(aggregation_method=subset_metrics, category_field='Type1')

    try:
        top_level_metrics.report(data)
        subset_aggregation.report(data)
    finally:
        top_level_metrics.close()
        subset_aggregation.close()

    with open(tmp_path / 'metrics.csv') as f:
        top_level_rows = list(csv.DictReader(f))
    assert len(top_level_rows) == 1
    assert set(top_level_rows[0]) == {'cllr'}

    with open(tmp_path / 'Type1_metrics.csv') as f:
        category_rows = list(csv.DictReader(f))
    assert [row['Type1'] for row in category_rows] == ['XXX', 'YYY']
    assert all('cllr' in row for row in category_rows)

    assert not (tmp_path / 'Type1=XXX' / 'metrics.csv').exists()
    assert not (tmp_path / 'Type1=YYY' / 'metrics.csv').exists()

from pathlib import Path

import numpy as np

from lir.config import ConfigValue
from lir.config.transform import parse_module
from lir.data.models import FeatureData, InstanceData
from lir.transform.csv_writer import CsvWriter
from lir.transform.pairing import SourcePairing


def test_csv_writer_uses_feature_names(tmp_path: Path):
    output_file = tmp_path / 'features.csv'
    instances = FeatureData(features=np.arange(6).reshape(3, 2), feature_names=['a', 'b'])

    CsvWriter(output_file, include_batch_number=False, include_fields=['features']).apply(instances)

    assert output_file.read_text().splitlines() == ['features.a,features.b', '0,1', '2,3', '4,5']


def test_csv_writer_numbered_headers_without_feature_names(tmp_path: Path):
    output_file = tmp_path / 'features.csv'
    instances = FeatureData(features=np.arange(6).reshape(3, 2))

    CsvWriter(output_file, include_batch_number=False, include_fields=['features']).apply(instances)

    assert output_file.read_text().splitlines()[0] == 'features.0,features.1'


def test_csv_writer_uses_feature_names_for_all_fields(tmp_path: Path):
    output_file = tmp_path / 'features.csv'
    instances = FeatureData(
        features=np.arange(6).reshape(3, 2),
        feature_names=['a', 'b'],
        hypothesis=np.array([0, 1, 0]),
    )

    # without `include_fields`, all (ndarray) fields are written, including `features`
    CsvWriter(output_file).apply(instances)

    header = output_file.read_text().splitlines()[0]
    assert header == 'batch,hypothesis,features.a,features.b'


def test_csv_writer_paired_features_use_feature_names(tmp_path: Path):
    output_file = tmp_path / 'features.csv'
    instances = FeatureData(
        features=np.arange(12, dtype=float).reshape(6, 2),
        feature_names=['K39', 'Pb208'],
        source_ids=np.array(['a', 'a', 'b', 'b', 'c', 'c']),
    )
    pairs = SourcePairing().pair(instances)

    CsvWriter(output_file, include_batch_number=False, include_fields=['features']).apply(pairs)

    header = output_file.read_text().splitlines()[0]
    assert header == 'features.0.K39,features.0.Pb208,features.1.K39,features.1.Pb208'


def test_csv_writer_single_named_feature(tmp_path: Path):
    output_file = tmp_path / 'named.csv'
    instances = FeatureData(features=np.arange(3).reshape(3, 1), feature_names=['a'])

    CsvWriter(output_file, include_batch_number=False, include_fields=['features']).apply(instances)

    assert output_file.read_text().splitlines()[0] == 'features.a'


def test_csv_writer_single_unnamed_feature(tmp_path: Path):
    output_file = tmp_path / 'unnamed.csv'
    instances = FeatureData(features=np.arange(3).reshape(3, 1))

    CsvWriter(output_file, include_batch_number=False, include_fields=['features']).apply(instances)

    assert output_file.read_text().splitlines()[0] == 'features'


def test_csv_writer_excluded_features_are_not_written(tmp_path: Path):
    output_file = tmp_path / 'features.csv'
    instances = FeatureData(
        features=np.arange(6).reshape(3, 2),
        feature_names=['a', 'b'],
        hypothesis=np.array([0, 1, 0]),
    )

    CsvWriter(output_file, include_batch_number=False, exclude_fields=['features']).apply(instances)

    assert output_file.read_text().splitlines() == ['hypothesis', '0', '1', '0']


def test_csv_writer_non_feature_data_written_as_is(tmp_path: Path):
    class BareData(InstanceData):
        def __len__(self) -> int:
            return self.hypothesis.shape[0] if self.hypothesis is not None else 0

    output_file = tmp_path / 'data.csv'
    instances = BareData(hypothesis=np.array([0, 1, 0]), meta=np.arange(6, dtype=float).reshape(3, 2))  # type: ignore

    CsvWriter(output_file, include_batch_number=False).apply(instances)

    assert output_file.read_text().splitlines() == ['hypothesis,meta.0,meta.1', '0,0.0,1.0', '1,2.0,3.0', '0,4.0,5.0']


def test_csv_writer_parsing(tmp_path: Path):
    writer = parse_module(
        ConfigValue.wrap([], {'method': 'csv_writer', 'path': 'features.csv', 'include_batch_number': False}),
        tmp_path,
    )
    assert isinstance(writer, CsvWriter)
    assert writer.path == tmp_path / 'features.csv'

    instances = FeatureData(features=np.arange(6).reshape(3, 2), feature_names=['a', 'b'])
    writer.apply(instances)
    assert (tmp_path / 'features.csv').read_text().splitlines()[0] == 'features.a,features.b'

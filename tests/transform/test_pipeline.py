from pathlib import Path

import numpy as np
import pytest

from lir.config import ConfigValue
from lir.config.transform import parse_module
from lir.data.models import FeatureData
from lir.transform import Identity
from lir.transform.pairing import SourcePairing
from lir.transform.pipeline import LoggingPipeline


@pytest.mark.parametrize(
    'module_name,config',
    [
        ('pipeline', {'steps': {'identity': 'identity'}}),
        ('logging_pipeline', {'steps': {'identity': 'identity'}}),
    ],
)
def test_parsing(module_name: str, config: dict):
    try:
        parse_module(ConfigValue.wrap([], {'method': module_name} | config), Path('/'))
    except Exception as e:
        pytest.fail(f'unable to load module `{module_name}` from registry: {e}')


def test_logging_pipeline_uses_feature_names(tmp_path: Path):
    output_file = tmp_path / 'pipeline.csv'
    instances = FeatureData(
        features=np.arange(6).reshape(3, 2),
        feature_names=['a', 'b'],
        hypothesis=np.array([0, 1, 0]),
    )
    pipeline = LoggingPipeline(steps=[('identity', Identity())], output_file=output_file)
    pipeline.apply(instances)

    header = output_file.read_text().splitlines()[0]
    assert header == 'batch,label,features.a,features.b,identity.a,identity.b'


def test_logging_pipeline_numbered_headers_without_feature_names(tmp_path: Path):
    output_file = tmp_path / 'pipeline.csv'
    instances = FeatureData(features=np.arange(6).reshape(3, 2), hypothesis=np.array([0, 1, 0]))
    pipeline = LoggingPipeline(steps=[('identity', Identity())], output_file=output_file)
    pipeline.apply(instances)

    header = output_file.read_text().splitlines()[0]
    assert header == 'batch,label,features.0,features.1,identity.0,identity.1'


def test_logging_pipeline_drops_feature_names_on_shape_change(tmp_path: Path):
    output_file = tmp_path / 'pipeline.csv'
    instances = FeatureData(
        features=np.arange(6).reshape(3, 2),
        feature_names=['a', 'b'],
        hypothesis=np.array([0, 1, 0]),
    )

    def subset(features: np.ndarray) -> np.ndarray:
        return features[:, :1]

    pipeline = LoggingPipeline(steps=[('subset', subset)], output_file=output_file)
    result = pipeline.apply(instances)

    assert result.feature_names is None
    header = output_file.read_text().splitlines()[0]
    assert header == 'batch,label,features.a,features.b,subset'


def test_logging_pipeline_drops_feature_names_when_columns_are_reordered(tmp_path: Path):
    output_file = tmp_path / 'pipeline.csv'
    instances = FeatureData(
        features=np.arange(6).reshape(3, 2),
        feature_names=['a', 'b'],
        hypothesis=np.array([0, 1, 0]),
    )

    def reverse(features: np.ndarray) -> np.ndarray:
        return features[:, ::-1]

    pipeline = LoggingPipeline(steps=[('reverse', reverse)], output_file=output_file)
    result = pipeline.apply(instances)

    assert result.feature_names is None
    header = output_file.read_text().splitlines()[0]
    assert header == 'batch,label,features.a,features.b,reverse.0,reverse.1'


def test_logging_pipeline_paired_features_use_feature_names(tmp_path: Path):
    output_file = tmp_path / 'pipeline.csv'
    instances = FeatureData(
        features=np.arange(12, dtype=float).reshape(6, 2),
        feature_names=['K39', 'Pb208'],
        source_ids=np.array(['a', 'a', 'b', 'b', 'c', 'c']),
    )
    pairs = SourcePairing().pair(instances)
    LoggingPipeline(steps=[('identity', Identity())], output_file=output_file).apply(pairs)

    header = output_file.read_text().splitlines()[0].split(',')
    assert header[:2] == ['batch', 'label']
    assert header[2:] == [
        'features.0.K39',
        'features.0.Pb208',
        'features.1.K39',
        'features.1.Pb208',
        'identity.0.K39',
        'identity.0.Pb208',
        'identity.1.K39',
        'identity.1.Pb208',
    ]

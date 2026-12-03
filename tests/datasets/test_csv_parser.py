from pathlib import Path

import numpy as np
import pytest

from lir.config.base import ConfigValue
from lir.data.models import FeatureData
from lir.datasets.feature_data_csv import (
    FeatureDataCsvParser,
    feature_data_csv_file_parser,
)
from lir.splitting_strategies import RoleAssignment


@pytest.mark.parametrize(
    'file_contents,parser_args,expected_result,description',
    [
        ('', {}, None, 'empty data'),
        (
            'feature1,feature2\n1,1\n',
            {},
            FeatureData(features=np.ones((1, 2)), feature_names=['feature1', 'feature2']),
            '1 row, 2 features',
        ),
        (
            'feature1,feature2\n1,1\n1\n',
            {},
            None,
            'incomplete row',
        ),
        (
            'feature1,feature2\na,1\n',
            {},
            None,
            'non-numeric feature',
        ),
        (
            'feature1,feature2\n0,1\n2,3\n',
            {},
            FeatureData(features=np.arange(4).reshape(2, 2), feature_names=['feature1', 'feature2']),
            '2 rows, 2 features',
        ),
        (
            'feature1,feature2\n1,1\n',
            {'hypothesis_column': 'label'},
            None,
            'hypothesis_column refers to non-existent column',
        ),
        (
            'label,feature1,feature2\n1,1,1\n',
            {'hypothesis_column': 'label'},
            FeatureData(hypothesis=np.array([1]), features=np.ones((1, 2)), feature_names=['feature1', 'feature2']),
            '1 row, 2 features, with label',
        ),
        (
            'label,feature1,feature2\n2,1,1\n',
            {'hypothesis_column': 'label'},
            None,
            '1 row, 2 features, bad label',
        ),
        (
            'label,source_id,feature1,feature2\n0,10,1,1\n',
            {'hypothesis_column': 'label', 'source_id_column': 'source_id'},
            FeatureData(
                source_ids=np.array(['10']),
                hypothesis=np.array([0]),
                features=np.ones((1, 2)),
                feature_names=['feature1', 'feature2'],
            ),
            '1 row, 2 features, with label, source_id',
        ),
        (
            'source_id0,source_id1,feature1,feature2\n10,11,1,1\n',
            {'source_id_column': ['source_id0', 'source_id1']},
            FeatureData(
                source_ids=np.array([['10', '11']]),
                features=np.ones((1, 2)),
                feature_names=['feature1', 'feature2'],
            ),
            '1 row, two source_id columns',
        ),
        (
            'source_id0,source_id1,feature1,feature2\n10,11,1,1\n',
            {'source_id_column': ['source_id0', 'source_id2']},
            None,
            '1 row, invalid source_id column',
        ),
        (
            'source_id0,source_id1,source_id2,feature1,feature2\n10,11,12,1,1\n',
            {'source_id_column': ['source_id0', 'source_id1', 'source_id2']},
            None,
            '1 row, three source_id columns',
        ),
        (
            'source_id,instance_id,feature1,feature2\n10,11,1,1\n',
            {'instance_id_column': 'instance_id', 'source_id_column': 'source_id'},
            FeatureData(
                source_ids=np.array(['10']),
                instance_ids=np.array(['11']),
                features=np.ones((1, 2)),
                feature_names=['feature1', 'feature2'],
            ),
            '1 row, 2 features, with source_id, instance_id',
        ),
        (
            'feature1,feature2,role\n0,1,train\n2,3,test\n',
            {'role_assignment_column': 'role'},
            FeatureData(
                features=np.arange(4).reshape(2, 2),
                feature_names=['feature1', 'feature2'],
                role_assignments=np.array([RoleAssignment.TRAIN.value, RoleAssignment.TEST.value]),
            ),
            '2 rows, 2 features, with roles',
        ),
        (
            'feature1,feature2,role\n0,1,train\n2,3,validate\n',
            {'role_assignment_column': 'role'},
            None,
            '2 rows, 2 features, with bad role',
        ),
        (
            'feature1,feature2,feature3,feature4\n1,2,3,4\n',
            {'ignore_columns': ['feature1', 'feature4']},
            FeatureData(features=np.array([[2, 3]]), feature_names=['feature2', 'feature3']),
            '1 row, 2 features, 2 ignored',
        ),
        (
            'feature1,feature2,feature3,feature4\n1,2,3,4\n',
            {'feature_columns': ['feature2', 'feature3']},
            FeatureData(features=np.array([[2, 3]]), feature_names=['feature2', 'feature3']),
            '1 row, 2 explicit features',
        ),
        (
            'feature1,feature2,feature3,duration1\n1,2,3,99\n',
            {'extra_fields': [{'name': 'duration1', 'column': 'duration1', 'cell_type': 'int'}]},
            FeatureData(
                features=np.array([[1, 2, 3]]),
                feature_names=['feature1', 'feature2', 'feature3'],
                duration1=np.array([99]),
            ),
            '1 row, 3 features, with 1 extra field',
        ),
        (
            'feature1,feature2,feature3,duration1\n1,2,3,99\n',
            {'extra_fields': [{'column': 'duration1', 'cell_type': 'int'}]},
            FeatureData(
                features=np.array([[1, 2, 3]]),
                feature_names=['feature1', 'feature2', 'feature3'],
                duration1=np.array([99]),
            ),
            '1 row, 3 features, with 1  extra field (no name)',
        ),
        (
            'feature1,feature2,feature3,duration1\n1,2,3,99\n',
            {'extra_fields': [{'name': 'duration', 'column': 'duration1'}]},
            FeatureData(
                features=np.array([[1, 2, 3]]),
                feature_names=['feature1', 'feature2', 'feature3'],
                duration=np.array(['99']),
            ),
            '1 row, 3 features, with 1d extra field (no cell_type)',
        ),
        (
            'feature1,feature2,feature3,duration1\n1,2,3,99\n',
            {'extra_fields': [{'column': 'duration1'}]},
            FeatureData(
                features=np.array([[1, 2, 3]]),
                feature_names=['feature1', 'feature2', 'feature3'],
                duration1=np.array(['99']),
            ),
            '1 row, 3 features, with 1d extra field (no name, no cell_type)',
        ),
        (
            'feature1,feature2,feature3,duration1\n1,2,3,99\n',
            {'extra_fields': ['duration1']},
            FeatureData(
                features=np.array([[1, 2, 3]]),
                feature_names=['feature1', 'feature2', 'feature3'],
                duration1=np.array(['99']),
            ),
            '1 row, 3 features, with 1d extra field (shorthand)',
        ),
    ],
)
def test_csv_parser(
    tmp_path: Path, file_contents: str, parser_args: dict[str, str], expected_result: FeatureData, description: str
):
    csv_file = tmp_path / 'data.csv'
    with open(csv_file, 'w') as f:
        f.write(file_contents)

    parser_args['file'] = str(csv_file)
    parser_args = ConfigValue.wrap([], parser_args)
    try:
        parser = feature_data_csv_file_parser(parser_args, tmp_path)
        actual_result = parser.get_instances()
        if expected_result is not None:
            assert actual_result == expected_result
        else:
            pytest.fail(f"'{description}' succeeded, but should raise an error")
    except Exception as e:
        if expected_result is not None:
            pytest.fail(f"while parsing '{description}': {e}", e)


def test_csv_parser_label_column_alias_warns(tmp_path: Path):
    csv_file = tmp_path / 'data.csv'
    csv_file.write_text('label,feature1,feature2\n1,1,1\n')

    parser_args = ConfigValue.wrap([], {'label_column': 'label', 'file': str(csv_file)})
    with pytest.warns(UserWarning, match='label_column'):
        parser = feature_data_csv_file_parser(parser_args, tmp_path)
    actual_result = parser.get_instances()

    assert actual_result == FeatureData(
        hypothesis=np.array([1]), features=np.ones((1, 2)), feature_names=['feature1', 'feature2']
    )


def test_csv_parser_feature_columns_string_raises(tmp_path: Path):
    csv_file = tmp_path / 'data.csv'
    csv_file.write_text('feature1,feature2\n1,1\n')

    # a single string is not a valid value for feature_columns; it should not silently fall back to implicit features
    with pytest.raises(ValueError, match='list of column names'):
        FeatureDataCsvParser(str(csv_file), feature_columns='feature1')

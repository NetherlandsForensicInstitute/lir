import numpy as np
import pytest

from lir.data.models import FeatureData
from lir.splitting_strategies import PredefinedCrossValidation, PredefinedTrainTestSplit


def test_predefined_role_splitter():
    instances = FeatureData(
        features=np.arange(16).reshape(-1, 2), role_assignments=np.array(['train', 'test']).repeat(4)
    )
    splitter = PredefinedTrainTestSplit()
    splits = list(splitter.apply(instances))
    assert len(splits) == 1, 'exactly one split'

    training_set, test_set = splits[0]
    expected_training_features = np.arange(8).reshape(-1, 2)
    expected_test_features = expected_training_features + 8
    assert training_set == FeatureData(features=expected_training_features, role_assignments=np.array(['train'] * 4))
    assert test_set == FeatureData(features=expected_test_features, role_assignments=np.array(['test'] * 4))


def test_predefined_cross_validation_splitter():
    instances = FeatureData(features=np.arange(12).reshape(-1, 2), fold_assignments=np.array([0, 1, 0, 1, 0, 1]))
    splits = list(PredefinedCrossValidation().apply(instances))
    assert len(splits) == 2
    for i, (training_set, test_set) in enumerate(splits):
        assert np.all(training_set.fold_assignments != i)
        assert np.all(test_set.fold_assignments == i)


def test_predefined_cross_validation_requires_fold_assignments():
    instances = FeatureData(features=np.arange(12).reshape(-1, 2), role_assignments=np.array(['train'] * 6))
    with pytest.raises(ValueError, match='fold_assignments'):
        list(PredefinedCrossValidation().apply(instances))


def test_predefined_train_test_split_requires_role_assignments():
    instances = FeatureData(features=np.arange(12).reshape(-1, 2), fold_assignments=np.array([0, 1] * 3))
    with pytest.raises(ValueError, match='role_assignments'):
        list(PredefinedTrainTestSplit().apply(instances))

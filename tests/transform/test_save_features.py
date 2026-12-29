import numpy as np

from lir.data.models import FeatureData
from lir.transform.save_features import SaveFeatureTransformer


def test_save_features_stores_features_and_feature_names():
    instances = FeatureData(
        features=np.array([[1.0, 2.0], [3.0, 4.0]]),
        hypothesis=np.array([0, 1]),
        feature_names=['first', 'second'],
    )

    result = SaveFeatureTransformer('score').fit_apply(instances)

    assert np.array_equal(result.model_extra['score'], instances.features)
    assert result.model_extra['score_feature_names'] == ['first', 'second']
    assert result.feature_names == ['first', 'second']
    assert result[:1].model_extra['score_feature_names'] == ['first', 'second']


def test_save_features_without_feature_names():
    instances = FeatureData(features=np.array([[1.0, 2.0], [3.0, 4.0]]))

    result = SaveFeatureTransformer('score').fit_apply(instances)

    assert np.array_equal(result.model_extra['score'], instances.features)
    assert result.model_extra['score_feature_names'] is None

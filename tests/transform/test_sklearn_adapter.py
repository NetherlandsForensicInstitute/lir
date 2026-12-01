from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from lir.config import ConfigValue
from lir.config.transform import parse_module
from lir.data.models import FeatureData
from lir.transform import SklearnTransformer


def test_standard_scaler_keeps_feature_names():
    instances = FeatureData(features=np.array([[1.0, 10.0], [3.0, 30.0]]), feature_names=['K39', 'Pb208'])
    scaler = parse_module(ConfigValue.wrap([], {'method': 'standard_scaler'}), Path('/'))

    result = scaler.fit_apply(instances)
    assert result.feature_names == ['K39', 'Pb208']
    assert np.allclose(result.features, [[-1.0, -1.0], [1.0, 1.0]])


def test_other_sklearn_transformers_drop_feature_names():
    instances = FeatureData(features=np.array([[1.0, 10.0], [3.0, 30.0]]), feature_names=['K39', 'Pb208'])

    assert SklearnTransformer(PCA(n_components=2)).fit_apply(instances).feature_names is None

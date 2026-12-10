"""Tests verifying that objects that can be nested in an LR system are safe to pickle.

`lir.persistence.load_model` assumes LR systems are safe to unpickle, which requires
every nested component to survive a `pickle.dumps` round trip (issue #339).
"""

from pickle import dumps, loads

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from lir.aggregation.group import AggregationGroup
from lir.aggregation.llr_csv import LLRToCsv
from lir.aggregation.metrics_bars import MetricsBarPlot
from lir.aggregation.metrics_csv import WriteMetricsToCsv
from lir.aggregation.plot_each import PlotEach
from lir.aggregation.subset import SubsetAggregation
from lir.algorithms.bootstraps import BootstrapAtData, BootstrapEquidistant
from lir.algorithms.invariance_bounds import IVBounder
from lir.algorithms.isotonic_regression import IsotonicCalibrator
from lir.algorithms.kde import KDECalibrator
from lir.algorithms.mcmc import McmcLLRModel
from lir.algorithms.percentile_rank import PercentileRankTransformer
from lir.algorithms.svm import CalibratedSVC
from lir.bounding import NSourceBounder, StaticBounder
from lir.config.base import ConfigAttribute, ConfigValue
from lir.datasets.glass import GlassData
from lir.datasets.synthesized_normal_binary import SynthesizedNormalBinaryData, SynthesizedNormalData
from lir.datasets.synthesized_normal_multiclass import SynthesizedDimension, SynthesizedNormalMulticlassData
from lir.lrsystems.binary_lrsystem import BinaryLRSystem
from lir.lrsystems.score_based import ScoreBasedSystem
from lir.lrsystems.two_level import TwoLevelModelNormalKDE
from lir.metrics import cllr
from lir.splitting_strategies.auto import AutoCrossValidation, AutoTrainTestSplit
from lir.splitting_strategies.labels import CrossValidation, TrainTestSplit
from lir.splitting_strategies.leave_one_category_out import LeaveOneCategoryOut
from lir.splitting_strategies.pairs import PairsTrainTestSplit
from lir.splitting_strategies.predefined import PredefinedCrossValidation, PredefinedTrainTestSplit
from lir.splitting_strategies.sources import (
    LeaveOneSourceOut,
    LeaveTwoSourcesOut,
    SourcesCrossValidation,
    SourcesTrainTestSplit,
)
from lir.transform import BinaryClassifierTransformer, Identity, SklearnTransformer, as_transformer
from lir.transform.composite import CategoricalCompositeTransformer
from lir.transform.data_validator import ValidateFeatureDataType
from lir.transform.distance import ManhattanDistance
from lir.transform.pairing import InstancePairing, SourcePairing
from lir.transform.pipeline import Pipeline
from lir.transform.select_instances import SelectInstances, _MatchIntPattern
from lir.transform.tee import Tee
from lir.util import Bind


def _identity_factory() -> Identity:
    """Return a module-level factory callable used in tests."""
    return Identity()


def _plot_fn(_values) -> None:
    """Return a module-level plotting callable used in tests."""
    return None


class TestPickleRoundTrip:
    """Test that objects that can be nested in an LR system survive pickling."""

    @pytest.mark.parametrize(
        'factory',
        [
            # Config machinery objects.
            lambda: ConfigValue.wrap([], {}),
            lambda: ConfigAttribute(name='field', type=int, required=False),
            # Transformations.
            lambda: Identity(),
            lambda: Tee([]),
            lambda: as_transformer(StandardScaler()),
            lambda: SklearnTransformer(LogisticRegression()),
            lambda: BinaryClassifierTransformer(LogisticRegression()),
            lambda: as_transformer(np.sqrt),
            lambda: ValidateFeatureDataType(),
            lambda: PercentileRankTransformer(),
            lambda: SelectInstances(_MatchIntPattern.all),
            lambda: CategoricalCompositeTransformer(_identity_factory, 'field'),
            lambda: Pipeline([]),
            lambda: Pipeline([('scaler', as_transformer(Identity()))]),
            # Pairing functions.
            lambda: SourcePairing(seed=0),
            lambda: InstancePairing(seed=1),
            # Distance measures.
            lambda: ManhattanDistance(),
            # Calibrators and algorithms.
            lambda: IsotonicCalibrator(),
            lambda: KDECalibrator(bandwidth='silverman'),
            lambda: TwoLevelModelNormalKDE(),
            lambda: CalibratedSVC(),
            lambda: McmcLLRModel('normal', None, 'normal', None),
            lambda: BootstrapAtData(steps=[('clf', IsotonicCalibrator())]),
            lambda: BootstrapEquidistant(steps=[('clf', IsotonicCalibrator())]),
            # Bounders.
            lambda: StaticBounder(0, 20),
            lambda: NSourceBounder(StaticBounder(0, 20)),
            lambda: IVBounder(),
            # Aggregations.
            lambda: LLRToCsv(),
            lambda: WriteMetricsToCsv(path='test.csv', columns=[]),
            lambda: MetricsBarPlot(path='test.png', metrics={'llr': None}),
            lambda: SubsetAggregation(aggregation_method=LLRToCsv(), category_field='field'),
            lambda: AggregationGroup([]),
            lambda: PlotEach(plot_fn=_plot_fn, plot_name='plot'),
            # Data strategies (splitting strategies).
            lambda: TrainTestSplit(0.5),
            lambda: CrossValidation(folds=3),
            lambda: SourcesTrainTestSplit(0.5, seed=0),
            lambda: SourcesCrossValidation(3),
            lambda: LeaveOneSourceOut(),
            lambda: LeaveTwoSourcesOut(),
            lambda: LeaveOneCategoryOut(category_field='field'),
            lambda: PairsTrainTestSplit(0.5),
            lambda: PredefinedTrainTestSplit(),
            lambda: PredefinedCrossValidation(),
            lambda: AutoTrainTestSplit(seed=0),
            lambda: AutoCrossValidation(folds=3),
            # Metrics.
            lambda: cllr,
            lambda: Bind(cllr),
            # Data providers.
            lambda: SynthesizedNormalBinaryData(
                SynthesizedNormalData(mean=0, std=1, size=10),
                SynthesizedNormalData(mean=2, std=1, size=10),
                seed=0,
            ),
            lambda: SynthesizedNormalMulticlassData(
                num_source_ids=20, num_sources_per_source_id=6, dimensions=[SynthesizedDimension(0, 1, 1)], seed=0
            ),
            lambda: GlassData(),
        ],
        ids=[
            'ConfigValue',
            'ConfigAttribute',
            'Identity',
            'Tee',
            'StandardScalerTransformer',
            'SklearnTransformer',
            'BinaryClassifierTransformer',
            'FunctionTransformer',
            'ValidateFeatureDataType',
            'PercentileRankTransformer',
            'SelectInstances',
            'CategoricalCompositeTransformer',
            'PipelineEmpty',
            'PipelineScaler',
            'SourcePairing',
            'InstancePairing',
            'ManhattanDistance',
            'IsotonicCalibrator',
            'KDECalibrator',
            'TwoLevelModelNormalKDE',
            'CalibratedSVC',
            'McmcLLRModel',
            'BootstrapAtData',
            'BootstrapEquidistant',
            'StaticBounder',
            'NSourceBounder',
            'IVBounder',
            'LLRToCsv',
            'WriteMetricsToCsv',
            'MetricsBarPlot',
            'SubsetAggregation',
            'AggregationGroup',
            'PlotEach',
            'TrainTestSplit',
            'CrossValidation',
            'SourcesTrainTestSplit',
            'SourcesCrossValidation',
            'LeaveOneSourceOut',
            'LeaveTwoSourcesOut',
            'LeaveOneCategoryOut',
            'PairsTrainTestSplit',
            'PredefinedTrainTestSplit',
            'PredefinedCrossValidation',
            'AutoTrainTestSplit',
            'AutoCrossValidation',
            'cllr',
            'Bind',
            'SynthesizedNormalBinaryData',
            'SynthesizedNormalMulticlassData',
            'GlassData',
        ],
    )
    def test_pickle_round_trip(self, factory):
        """Check that a pickle round trip yields an object of the same type."""
        # Given an object that can be part of an LR system
        original = factory()

        # When the object is pickled and unpickled
        unpickled = loads(dumps(original))

        # Then the object is reconstructed as an object of the same type
        assert type(unpickled) is type(original)


class TestFittedSystemTraversal:
    """Test that all attributes of a fitted LR system are pickle safe."""

    @pytest.fixture
    def synthesized_data(self):
        """Provide a minimal data set for fitting."""
        return SynthesizedNormalBinaryData(
            SynthesizedNormalData(mean=0, std=1, size=50),
            SynthesizedNormalData(mean=2, std=1, size=50),
            seed=0,
        ).get_instances()

    @pytest.fixture
    def multiclass_data(self):
        """Provide a minimal data set with source ids for fitting."""
        return SynthesizedNormalMulticlassData(
            num_source_ids=20,
            num_sources_per_source_id=2,
            dimensions=[SynthesizedDimension(population_mean=0, population_std=5, sources_std=1)],
            seed=0,
        ).get_instances()

    @staticmethod
    def _assert_all_attributes_pickle_safe(obj: object, seen: set[int]) -> None:
        """Recursively verify that all attributes reachable from an object are pickle safe."""
        if id(obj) in seen or not hasattr(obj, '__dict__'):
            return
        seen.add(id(obj))
        for value in vars(obj).values():
            loads(dumps(value))
            if isinstance(value, (list, tuple)):
                for item in value:
                    loads(dumps(item))
            elif isinstance(value, dict):
                for item in value.values():
                    loads(dumps(item))
            TestFittedSystemTraversal._assert_all_attributes_pickle_safe(value, seen)

    @pytest.mark.parametrize(
        ('factory', 'data_fixture'),
        [
            (
                lambda: BinaryLRSystem(Pipeline([('scaler', SklearnTransformer(LogisticRegression()))])),
                'synthesized_data',
            ),
            (
                lambda: ScoreBasedSystem(
                    preprocessing_pipeline=Pipeline([]),
                    pairing_function=InstancePairing(seed=1),
                    evaluation_pipeline=None,
                ),
                'multiclass_data',
            ),
        ],
        ids=['BinaryLRSystem', 'ScoreBasedSystem'],
    )
    def test_fitted_system_attributes(self, factory, data_fixture, request):
        """Check that all attributes of a fitted system can be pickled."""
        # Given an unfitted LR system
        lrsystem = factory()
        lrsystem.fit(request.getfixturevalue(data_fixture))

        # When every attribute reachable from the fitted system is pickled
        self._assert_all_attributes_pickle_safe(lrsystem, set())

        # Then the whole system survives a round trip
        assert loads(dumps(lrsystem)) is not None

import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from lir.algorithms import invariance_bounds
from lir.algorithms.invariance_bounds import IVBounder
from lir.data.models import DataProvider, FeatureData, LLRData
from lir.datasets.alcohol_breath_analyser import AlcoholBreathAnalyser
from lir.transform.pipeline import Pipeline
from lir.util import Xn_to_Xy, odds_to_logodds, probability_to_logodds


class UnboundLRs(DataProvider):
    """
    Examples from paper:
        A transparent method to determine limit values for Likelihood Ratio systems, by
        Ivo Alberink, Jeannette Leegwater, Jonas Malmborg, Anders Nordgaard, Marjan Sjerps, Leen van der Ham
        In: Submitted for publication in 2025.
    """

    def get_llrs(self) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError('This method needs implementation in subclass')

    def get_instances(self) -> LLRData:
        llrs_h1, llrs_h2 = self.get_llrs()

        llrs = np.append(llrs_h1, llrs_h2)
        y = np.append(np.ones((len(llrs_h1), 1)), np.zeros((len(llrs_h2), 1)))
        return LLRData(features=llrs, hypothesis=y)


class BoundingExample4(UnboundLRs):
    """Simulated Log10-LRs, based on normal distributions."""

    def get_llrs(self) -> tuple[np.ndarray, np.ndarray]:
        np.random.seed(42)
        llrs_h1 = np.log10(np.exp(np.random.normal(1, 1, 100)))
        llrs_h2 = np.log10(np.exp(np.random.normal(0, 1, 1000)))

        return llrs_h1, llrs_h2


class BoundingExample5(UnboundLRs):
    """Log10-LRs from an LR-system for cartridge case marks."""

    def get_llrs(self) -> tuple[np.ndarray, np.ndarray]:
        dirname = Path(__file__).parent
        input_path = dirname / 'invariance_bounds'
        llrs_h1 = np.loadtxt(input_path / 'LLR_KM.csv')
        llrs_h2 = np.loadtxt(input_path / 'LLR_KNM.csv')

        return llrs_h1, llrs_h2


def test_calculate_invariance_bounds_does_not_convert_features_from_1d(caplog):
    data = LLRData(
        features=np.array([[1.0], [2.0], [-1.0], [-2.0]]),
        hypothesis=np.array([1, 1, 0, 0]),
    )

    with caplog.at_level('DEBUG', logger='lir.data.models'):
        invariance_bounds.calculate_invariance_bounds(data)

    assert '1d features are silently converted to 2d' not in caplog.text


class TestBounding(unittest.TestCase):
    def test_breath(self):
        llrs = AlcoholBreathAnalyser(ill_calibrated=True).get_instances()
        bounds = invariance_bounds.calculate_invariance_bounds(llrs)
        np.testing.assert_almost_equal(np.log10((0.1052741, 85.3731634)), bounds[:2], decimal=6)

    def test_iv_paper_examples(self):
        llr_threshold = np.arange(-2, 3, 0.001)

        llrs = BoundingExample4().get_instances()
        bounds = invariance_bounds.calculate_invariance_bounds(llrs, llr_threshold)
        np.testing.assert_almost_equal(np.log10((0.2382319, 2.7861212)), bounds[:2])

        llrs = BoundingExample5().get_instances()
        bounds = invariance_bounds.calculate_invariance_bounds(llrs, llr_threshold)
        np.testing.assert_almost_equal(np.log10((0.1412538, 38.1944271)), bounds[:2])

    def test_extreme_smallset(self):
        lrs = np.array([np.inf, 0])
        y = np.array([1, 0])
        data = LLRData(features=odds_to_logodds(lrs), hypothesis=y)

        bounds = invariance_bounds.calculate_invariance_bounds(data)
        np.testing.assert_almost_equal((-0.477, 0.477), bounds[:2])

    def test_extreme(self):
        lrs = np.array([np.inf, np.inf, np.inf, 0, 0, 0])
        y = np.array([1, 1, 1, 0, 0, 0])
        data = LLRData(features=odds_to_logodds(lrs), hypothesis=y)

        bounds = invariance_bounds.calculate_invariance_bounds(data)
        np.testing.assert_almost_equal((-0.845, 0.845), bounds[:2])

    def test_system01(self):
        lrs = np.array([0.01, 0.1, 1, 10, 100])

        bounds_bad = invariance_bounds.calculate_invariance_bounds(
            LLRData(features=odds_to_logodds(lrs), hypothesis=np.array([1, 1, 1, 0, 0]))
        )
        bounds_good1 = invariance_bounds.calculate_invariance_bounds(
            LLRData(features=odds_to_logodds(lrs), hypothesis=np.array([0, 0, 1, 1, 1]))
        )
        bounds_good2 = invariance_bounds.calculate_invariance_bounds(
            LLRData(features=odds_to_logodds(lrs), hypothesis=np.array([0, 0, 0, 1, 1]))
        )

        np.testing.assert_almost_equal((0, 0), bounds_bad[:2])
        np.testing.assert_almost_equal((-0.823, 0.574), bounds_good1[:2])
        np.testing.assert_almost_equal((-0.574, 0.823), bounds_good2[:2])

    def test_neutral_smallset(self):
        lrs = np.array([1, 1])
        y = np.array([1, 0])
        data = LLRData(features=odds_to_logodds(lrs), hypothesis=y)
        bounds = invariance_bounds.calculate_invariance_bounds(data)
        np.testing.assert_almost_equal((0, 0), bounds[:2])

    def test_bias(self):
        lrs = np.ones(10) * 10
        y = np.concatenate([np.ones(9), np.zeros(1)])
        data = LLRData(features=odds_to_logodds(lrs), hypothesis=y)
        bounds = invariance_bounds.calculate_invariance_bounds(data)
        np.testing.assert_almost_equal((0, 0.102), bounds[:2])

        lrs = np.concatenate([np.ones(10) * 10, np.ones(1)])
        y = np.concatenate([np.ones(10), np.zeros(1)])
        data = LLRData(features=odds_to_logodds(lrs), hypothesis=y)
        bounds = invariance_bounds.calculate_invariance_bounds(data)
        np.testing.assert_almost_equal((0, 0.581), bounds[:2])

        lrs = np.concatenate([np.ones(10) * 1000, np.ones(1) * 1.1])
        y = np.concatenate([np.ones(10), np.zeros(1)])
        data = LLRData(features=odds_to_logodds(lrs), hypothesis=y)
        bounds = invariance_bounds.calculate_invariance_bounds(data)
        np.testing.assert_almost_equal((0, 0.581), bounds[:2])

    def test_badly_performing_system(self):
        # the delta function is negative from the first threshold on; no positive upper bound exists
        data = LLRData(features=np.array([1.0, 10.0, 10.0]), hypothesis=np.array([1, 0, 0]))
        bounds = invariance_bounds.calculate_invariance_bounds(data)
        np.testing.assert_almost_equal((0, 0), bounds[:2])

    def test_negative_delta_at_last_threshold(self):
        # the delta function is negative at the last threshold; no negative lower bound exists
        data = LLRData(features=np.array([-10.0, -10.0, -10.0, -1.0]), hypothesis=np.array([1, 1, 0, 1]))
        bounds = invariance_bounds.calculate_invariance_bounds(data)
        np.testing.assert_almost_equal((0, 0), bounds[:2])

    def test_bounded_calibrated_scorer(self):
        rng = np.random.default_rng(0)

        X0 = rng.normal(loc=-1, scale=1, size=(1000, 1))
        X1 = rng.normal(loc=+1, scale=1, size=(1000, 1))
        X, y = Xn_to_Xy(X0, X1)

        bounder = IVBounder()
        pipeline = Pipeline(
            [
                ('logit', LogisticRegression()),
                ('to_logodds', probability_to_logodds),
                ('iv', bounder),
            ]
        )
        pipeline.fit(FeatureData(features=X, hypothesis=y))
        bounds = (bounder.lower_llr_bound, bounder.upper_llr_bound)
        np.testing.assert_almost_equal((-1.6170015, 2.1899985), bounds)


if __name__ == '__main__':
    unittest.main()

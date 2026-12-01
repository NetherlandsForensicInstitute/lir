"""
Tests for the bi-Gaussianized calibrator.

The glass data fixture (``glass_calibration_data.npz``) contains the glass
scores and the saved bi-Gaussianized calibration results from the reference
MATLAB implementation of Morrison, Vegeer, and Borchert (2026). The fixture is
used to verify the implementation against the published results for the glass
data (a target standard deviation of approximately 5.41) and against the saved
cross-validated calibrated likelihood ratios.
"""

from pathlib import Path

import numpy as np
import pytest

from lir import FeatureData
from lir.algorithms.bi_gaussianized_calibration import (
    BiGaussianizedCalibrator,
    Cllr_to_sigma,
    EER_to_sigma,
    beta_binomial_EER,
    cllr,
    isj_bandwidth,
    sigma_to_Cllr,
    sigma_to_EER,
)
from lir.data.models import LLRData
from lir.transform.base import Transformer


def glass_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load the glass scores, source ids, and saved calibrated likelihood ratios.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        Different-source scores, same-source scores, different-source ids,
        same-source ids, and the saved natural-log likelihood ratios of the
        reference implementation.
    """
    data = np.load(Path(__file__).parent / 'bi_gaussianized_calibration' / 'glass_calibration_data.npz')
    return data['scores_d'], data['scores_s'], data['indices_d'], data['indices_s'], data['saved_lnlr']


def glass_instances() -> tuple[FeatureData, np.ndarray]:
    """
    Build the FeatureData of all glass instances.

    Returns
    -------
    tuple[FeatureData, np.ndarray]
        Glass instances and the corresponding 1-dimensional scores.
    """
    sc_d, sc_s, idx_d, idx_s, _ = glass_data()
    scores = np.concatenate([sc_d, sc_s])
    instances = FeatureData(
        features=scores.reshape(-1, 1),
        hypothesis=np.concatenate([np.zeros(sc_d.size, dtype=int), np.ones(sc_s.size, dtype=int)]),
        source_ids=np.vstack([idx_d, np.column_stack([idx_s, idx_s])]),
    )
    return instances, scores


class TestSigmaCllrChain:
    """Tests for the conversion functions between sigma, Cllr, and EER."""

    def test_sigma_to_Cllr_known_values(self) -> None:
        # values verified against the reference implementation
        assert sigma_to_Cllr(3.0) == pytest.approx(0.240021, rel=1e-4)
        assert sigma_to_Cllr(5.0) == pytest.approx(0.024821, rel=1e-4)
        assert sigma_to_Cllr(5.4) == pytest.approx(0.0140363, rel=1e-4)
        assert sigma_to_Cllr(6.0) == pytest.approx(0.0055533, rel=1e-4)

    def test_Cllr_to_sigma_inverse(self) -> None:
        for sigma in (2.0, 3.0, 5.4, 8.0):
            assert Cllr_to_sigma(sigma_to_Cllr(sigma)) == pytest.approx(sigma, abs=1e-5)

    def test_Cllr_to_sigma_extremes(self) -> None:
        assert Cllr_to_sigma(0.0) == np.inf
        assert Cllr_to_sigma(1.0) == 0.0
        assert Cllr_to_sigma(2.0) == 0.0

    def test_sigma_to_EER_known_value(self) -> None:
        assert sigma_to_EER(5.400282763323253) == pytest.approx(0.0034655, rel=1e-5)

    def test_beta_binomial_EER(self) -> None:
        # uniform prior: EER* = (n * EER + 1) / (n + 2)
        assert beta_binomial_EER(0.1, 100) == pytest.approx(11 / 102)
        assert beta_binomial_EER(0.0, 100) == pytest.approx(1 / 102)
        # the correction moves the EER away from 0
        assert beta_binomial_EER(0.001, 100) > 0.001

    def test_Cllr_to_sigma_with_beta_binomial_correction(self) -> None:
        # full chain verified against the reference implementation for the glass data
        sigma = Cllr_to_sigma(0.0014137)
        eer = sigma_to_EER(sigma)
        sigma_corrected = EER_to_sigma(beta_binomial_EER(eer, 318))
        assert sigma_corrected == pytest.approx(5.4012, rel=1e-3)


class TestCllr:
    """Tests for the Cllr computation."""

    def test_known_value(self) -> None:
        assert cllr(np.array([1.0, 2.0]), np.array([-1.0, -2.0])) == pytest.approx(0.31753, rel=1e-4)

    def test_perfect_scores(self) -> None:
        # perfectly separated scores yield a Cllr close to 0
        assert cllr(np.array([10.0, 20.0]), np.array([-10.0, -20.0])) < 1e-3

    def test_neutral_scores(self) -> None:
        # all-neutral scores yield a Cllr of 1 (the maximum value)
        assert cllr(np.zeros(10), np.zeros(10)) == pytest.approx(1.0)


class TestIsjBandwidth:
    """Tests for the ISJ bandwidth."""

    def test_positive(self) -> None:
        rng = np.random.default_rng(0)
        assert isj_bandwidth(rng.normal(size=100)) > 0.0

    def test_known_values(self) -> None:
        sc_d, sc_s, _, _, _ = glass_data()
        finite_all = np.concatenate([sc_d[np.isfinite(sc_d)], sc_s])
        min_finite = finite_all.min()
        d_replaced = np.where(np.isfinite(sc_d), sc_d, min_finite)
        assert isj_bandwidth(sc_s) == pytest.approx(0.16764, rel=1e-4)
        assert isj_bandwidth(d_replaced) == pytest.approx(0.00652676, rel=1e-4)

    def test_scaling(self) -> None:
        # the bandwidth scales linearly under a positive linear transform
        rng = np.random.default_rng(1)
        x = rng.normal(size=200)
        assert isj_bandwidth(2.5 * x + 3.0) == pytest.approx(2.5 * isj_bandwidth(x), rel=1e-8)

    def test_errors(self) -> None:
        with pytest.raises(ValueError, match='at least two scores'):
            isj_bandwidth(np.array([1.0]))
        with pytest.raises(ValueError, match='at least two distinct'):
            isj_bandwidth(np.array([1.0, 1.0, 1.0]))


class TestBiGaussianizedCalibrator:
    """Tests for the calibrator itself."""

    def test_apply_before_fit(self) -> None:
        instances = FeatureData(features=np.array([[0.0]]), hypothesis=np.array([1]))
        with pytest.raises(ValueError, match='before fit'):
            BiGaussianizedCalibrator().apply(instances)

    def test_not_a_feature_data(self) -> None:
        with pytest.raises(ValueError):
            BiGaussianizedCalibrator().fit(np.array([[0.0]]))

    def test_missing_hypothesis(self) -> None:
        instances = FeatureData(features=np.array([[0.0], [1.0]]))
        with pytest.raises(ValueError):
            BiGaussianizedCalibrator().fit(instances)

    def test_single_class(self) -> None:
        instances = FeatureData(features=np.array([[0.0], [1.0]]), hypothesis=np.array([0, 0]))
        with pytest.raises(ValueError, match='both hypotheses'):
            BiGaussianizedCalibrator().fit(instances)

    def test_positive_infinity(self) -> None:
        instances = FeatureData(
            features=np.array([[0.0], [1.0], [np.inf]]),
            hypothesis=np.array([0, 1, 1]),
        )
        with pytest.raises(ValueError, match='positive infinity'):
            BiGaussianizedCalibrator().fit(instances)

    def test_same_source_minimum_below_different_source_minimum(self) -> None:
        instances = FeatureData(
            features=np.array([[-1.0], [0.0], [1.0]]),
            hypothesis=np.array([1, 0, 0]),
        )
        with pytest.raises(ValueError, match='minimum value of the same-source'):
            BiGaussianizedCalibrator().fit(instances)

    def test_compression_too_large(self) -> None:
        instances = FeatureData(
            features=np.array([[0.0], [0.5], [1.0], [2.0]]),
            hypothesis=np.array([0, 0, 1, 1]),
        )
        with pytest.raises(ValueError, match='smaller than the number of sources'):
            BiGaussianizedCalibrator(compression=2.0).fit(instances)

    def test_negative_compression(self) -> None:
        with pytest.raises(ValueError, match='compression must be 0 or larger'):
            BiGaussianizedCalibrator(compression=-1.0)

    def test_fit_returns_self(self) -> None:
        calibrator = BiGaussianizedCalibrator()
        instances = FeatureData(
            features=np.array([[0.0], [0.5], [1.0], [2.0]]),
            hypothesis=np.array([0, 0, 1, 1]),
        )
        assert calibrator.fit(instances) is calibrator

    def test_transformer_interface(self) -> None:
        assert isinstance(BiGaussianizedCalibrator(), Transformer)

    def test_synthetic_fit_apply(self) -> None:
        rng = np.random.default_rng(42)
        scores_s = rng.normal(2.0, 1.0, 300)
        scores_d = rng.normal(-2.0, 1.0, 300)
        instances = FeatureData(
            features=np.concatenate([scores_d, scores_s]).reshape(-1, 1),
            hypothesis=np.concatenate([np.zeros(300, dtype=int), np.ones(300, dtype=int)]),
        )
        calibrator = BiGaussianizedCalibrator()
        calibrator.fit(instances)
        assert calibrator.sigma_target is not None
        assert calibrator.sigma_target > 0.0

        output = calibrator.apply(instances)
        assert isinstance(output, LLRData)
        assert output.features.shape == (600, 1)
        assert np.all(np.isfinite(output.features))

        # the calibrated likelihood ratios are monotone in the scores
        lnlrs = output.llrs
        order = np.argsort(np.concatenate([scores_d, scores_s]))
        assert np.all(np.diff(lnlrs[order]) >= -1e-12)

    def test_synthetic_without_source_ids(self) -> None:
        rng = np.random.default_rng(42)
        scores_s = rng.normal(2.0, 1.0, 100)
        scores_d = rng.normal(-2.0, 1.0, 100)
        instances = FeatureData(
            features=np.concatenate([scores_d, scores_s]).reshape(-1, 1),
            hypothesis=np.concatenate([np.zeros(100, dtype=int), np.ones(100, dtype=int)]),
        )
        calibrator = BiGaussianizedCalibrator()
        calibrator.fit(instances)
        assert calibrator.apply(instances).features.shape == (200, 1)

    def test_compression_zero(self) -> None:
        rng = np.random.default_rng(42)
        scores_s = rng.normal(2.0, 1.0, 100)
        scores_d = rng.normal(-2.0, 1.0, 100)
        instances = FeatureData(
            features=np.concatenate([scores_d, scores_s]).reshape(-1, 1),
            hypothesis=np.concatenate([np.zeros(100, dtype=int), np.ones(100, dtype=int)]),
        )
        calibrator = BiGaussianizedCalibrator(compression=0.0)
        calibrator.fit(instances)
        assert calibrator.apply(instances).features.shape == (200, 1)

    def test_affine_invariance(self) -> None:
        # calibrating rescaled scores yields the same calibrated likelihood ratios
        rng = np.random.default_rng(7)
        scores_s = rng.normal(2.0, 1.0, 200)
        scores_d = rng.normal(-2.0, 1.0, 200)
        test_scores = rng.normal(0.0, 1.5, 50)

        def run(scale: float, offset: float) -> np.ndarray:
            instances = FeatureData(
                features=(scale * np.concatenate([scores_d, scores_s]) + offset).reshape(-1, 1),
                hypothesis=np.concatenate([np.zeros(200, dtype=int), np.ones(200, dtype=int)]),
            )
            calibrator = BiGaussianizedCalibrator()
            calibrator.fit(instances)
            test = FeatureData(
                features=(scale * test_scores + offset).reshape(-1, 1), hypothesis=np.zeros(50, dtype=int)
            )
            return np.asarray(calibrator.apply(test).llrs).ravel()

        assert np.allclose(run(1.0, 0.0), run(3.7, -11.2), atol=1e-8)

    def test_negative_infinity_different_source(self) -> None:
        # negative infinity values for different-source scores are supported
        rng = np.random.default_rng(42)
        scores_d = rng.normal(-2.0, 1.0, 100)
        scores_d[:40] = -np.inf
        scores_s = rng.normal(2.0, 1.0, 100)
        instances = FeatureData(
            features=np.concatenate([scores_d, scores_s]).reshape(-1, 1),
            hypothesis=np.concatenate([np.zeros(100, dtype=int), np.ones(100, dtype=int)]),
        )
        calibrator = BiGaussianizedCalibrator()
        calibrator.fit(instances)

        test = FeatureData(
            features=np.array([[-np.inf], [0.0]]),
            hypothesis=np.array([0, 1]),
        )
        output = calibrator.apply(test)
        lnlrs = np.asarray(output.llrs).ravel()
        # the -inf score is mapped to the lowest calibrated likelihood ratio
        assert lnlrs[0] == lnlrs.min()

    def test_negative_infinity_test_without_training_negative_infinity(self) -> None:
        rng = np.random.default_rng(42)
        instances = FeatureData(
            features=np.concatenate([rng.normal(-2.0, 1.0, 100), rng.normal(2.0, 1.0, 100)]).reshape(-1, 1),
            hypothesis=np.concatenate([np.zeros(100, dtype=int), np.ones(100, dtype=int)]),
        )
        calibrator = BiGaussianizedCalibrator()
        calibrator.fit(instances)
        test = FeatureData(features=np.array([[-np.inf]]), hypothesis=np.array([0]))
        with pytest.raises(ValueError, match='training data does not'):
            calibrator.apply(test)

    def test_negative_infinity_same_source(self) -> None:
        rng = np.random.default_rng(42)
        scores_d = rng.normal(-2.0, 1.0, 100)
        scores_s = rng.normal(2.0, 1.0, 100)
        scores_s[0] = -np.inf
        instances = FeatureData(
            features=np.concatenate([scores_d, scores_s]).reshape(-1, 1),
            hypothesis=np.concatenate([np.zeros(100, dtype=int), np.ones(100, dtype=int)]),
        )
        with pytest.raises(ValueError, match='minimum value of the same-source'):
            BiGaussianizedCalibrator().fit(instances)

    def test_clamping(self) -> None:
        # scores outside the training range are clamped to the training range
        rng = np.random.default_rng(42)
        scores = np.concatenate([rng.normal(-2.0, 1.0, 100), rng.normal(2.0, 1.0, 100)])
        instances = FeatureData(
            features=scores.reshape(-1, 1),
            hypothesis=np.concatenate([np.zeros(100, dtype=int), np.ones(100, dtype=int)]),
        )
        calibrator = BiGaussianizedCalibrator()
        calibrator.fit(instances)
        test = FeatureData(
            features=np.array([[-100.0], [scores.min()], [scores.max()], [100.0]]),
            hypothesis=np.zeros(4, dtype=int),
        )
        lnlrs = np.asarray(calibrator.apply(test).llrs).ravel()
        assert lnlrs[0] == lnlrs[1]
        assert lnlrs[2] == lnlrs[3]


class TestGlassData:
    """
    Tests against the published results for the glass data.

    The glass data and the saved calibration results are from the reference
    implementation of bi-Gaussianized calibration of Morrison, Vegeer, and
    Borchert (2026). The paper reports a target standard deviation of
    approximately 5.41 for the glass data.
    """

    def test_glass_sigma_target(self) -> None:
        instances, _ = glass_instances()
        calibrator = BiGaussianizedCalibrator()
        calibrator.fit(instances)
        # the paper reports sigma = 5.41 for the glass data
        assert calibrator.sigma_target == pytest.approx(5.41, abs=0.05)

    def test_glass_calibrated_lnlrs(self) -> None:
        instances, scores = glass_instances()
        calibrator = BiGaussianizedCalibrator()
        calibrator.fit(instances)
        output = calibrator.apply(instances)

        lnlrs = np.asarray(output.llrs).ravel() * np.log(10.0)
        finite_d = np.isfinite(scores[: scores.size - 320])

        # the lowest finite different-source score is mapped to the lowest
        # calibrated likelihood ratio
        assert lnlrs[:51040][finite_d].min() == pytest.approx(-9.9072, abs=0.1)
        # the calibrated likelihood ratios of the same-source scores are positive
        assert np.all(lnlrs[51040:] > 0.0)
        # the -inf scores are mapped to the lowest calibrated likelihood ratio
        inf_mask = np.isneginf(scores[:51040])
        assert np.all(lnlrs[:51040][inf_mask] == lnlrs[:51040][finite_d].min())

    def test_glass_cross_validation(self) -> None:
        # replicate the cross-validation protocol of the reference implementation
        # and compare against the saved calibrated likelihood ratios
        sc_d, sc_s, idx_d, idx_s, saved = glass_data()
        scores = np.concatenate([sc_d, sc_s])
        labels = np.concatenate([np.zeros(sc_d.size, dtype=int), np.ones(sc_s.size, dtype=int)])
        ids = np.vstack([idx_d, np.column_stack([idx_s, idx_s])])

        # positions in the full array: different-source instances and same-source instances
        test_positions = (0, 23, 4709, 25094, 51040, 51200, 51359)
        for position in test_positions:
            ids_test = ids[position]
            hold_out = (ids[:, 0] == ids_test[0]) | (ids[:, 1] == ids_test[1])
            train = ~hold_out

            train_instances = FeatureData(
                features=scores[train].reshape(-1, 1),
                hypothesis=labels[train],
                source_ids=ids[train],
            )
            calibrator = BiGaussianizedCalibrator()
            calibrator.fit(train_instances)

            test_instances = FeatureData(
                features=scores[position : position + 1].reshape(1, 1),
                hypothesis=labels[position : position + 1],
                source_ids=ids[position : position + 1],
            )
            lnlr = float(np.asarray(calibrator.apply(test_instances).llrs).ravel()[0]) * np.log(10.0)
            assert lnlr == pytest.approx(saved[position], abs=0.15), f'position {position}'

#!/usr/bin/env python3

import unittest

import matplotlib.pyplot as plt
import numpy as np
import pytest

from lir import plotting
from lir.data.models import LLRData
from lir.util import odds_to_logodds


class TestPlotting(unittest.TestCase):
    def test_contexts(self):
        lrs = np.array([0.5, 0.5, 0.5, 1, 1, 2, 2, 2])
        llrs = odds_to_logodds(lrs)
        y = np.array([0, 0, 1, 0, 1, 0, 1, 1])
        llr_data = LLRData(features=llrs.reshape(-1, 1), hypothesis=y)

        # inside context
        with plotting.axes() as ax:
            ax.pav(llr_data)
            ax.title('PAV plot using savefig()')

        # without context
        fig, ax = plt.subplots()
        plotting.pav(ax, llr_data)
        plt.title('simple call with full control')
        plt.close(fig)

        # sub plots
        fig, axs = plt.subplots(2)
        plotting.pav(axs[0], llr_data)
        plotting.ece(axs[1], llr_data)
        plt.close(fig)

    def test_plot_calls(self):
        """Test all plotting calls with basic data.

        This test does not check the correctness of the plots, only that they
        can be created without errors.
        """
        lrs = np.array([0.5, 0.5, 0.5, 1, 1, 2, 2, 2, np.inf, 0])
        llrs = odds_to_logodds(lrs)
        y = np.array([0, 0, 1, 0, 1, 0, 1, 1, 1, 0])
        finite_index = (lrs > 0) & (lrs < np.inf)

        # The reshape(-1, 1) is to simulate single-feature data with one sample per row
        llr_data = LLRData(features=llrs.reshape(-1, 1), hypothesis=y)

        llr_data_with_scores = llr_data.replace(score=llr_data.features)
        llr_data_finite = llr_data[finite_index]

        # The LLRData interval is just a 3-column ndarray where each row is:
        # [llr_point_estimate, llr_lower_bound, llr_upper_bound]
        llrs_and_interval_ndarray = np.array(
            [
                [-2.0, -2.5, -1.5],
                [0.0, -0.5, 0.5],
                [2.0, 1.5, 2.5],
                [4.0, 3.5, 4.5],
                [10.0, 9.5, 10.5],
            ]
        )
        llr_data_intervals = LLRData(features=llrs_and_interval_ndarray)

        # Test that plots with invalid data raise exceptions.
        with pytest.raises(ValueError):
            # This should fail because of infinite LLRs.
            with plotting.axes() as ax:
                ax.nbe(llr_data)

            # This should fail as llr_data has no intervals.
            with plotting.axes() as ax:
                ax.llr_interval(llr_data)

        try:
            with plotting.axes() as ax:
                ax.pav(llr_data)

            with plotting.axes() as ax:
                ax.ece(llr_data)

            with plotting.axes() as ax:
                ax.tippett(llr_data)

            with plotting.axes() as ax:
                ax.nbe(llr_data_finite)

            with plotting.axes() as ax:
                ax.lr_histogram(llr_data_finite)

            with plotting.axes() as ax:
                ax.score_distribution(llr_data_with_scores)

            with plotting.axes() as ax:
                ax.score_to_llr(llr_data_with_scores)

            with plotting.axes() as ax:
                ax.llr_interval(llr_data_intervals)
        except Exception as e:
            self.fail(f'Unexpected failure creating plot(s), while using valid data: {e}')

    def test_score_plots_raise_informative_error_without_scores(self):
        """Score plots require scores and raise an actionable error if they are missing."""
        llr_data = LLRData(features=np.ones((10, 1)), hypothesis=np.array([0, 1] * 5))

        for plot in (plotting.score_distribution, plotting.score_to_llr):
            with self.assertRaises(ValueError) as context, plotting.axes() as ax:
                plot(ax, llr_data)

            message = str(context.exception)
            self.assertIn('Feature values for `score` are not available', message)
            self.assertIn('lir.transform.save_features.SaveFeatureTransformer', message)
            self.assertIn('save_as: score', message)

    def test_score_distribution_multiple_features(self):
        """Multiple score features are plotted in separate subplots with generic labels when unnamed."""
        scores = np.column_stack(
            [
                np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
                np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]),
                np.arange(10, dtype=float),
            ]
        )
        llr_data = LLRData(features=np.zeros((10, 1)), hypothesis=np.array([0, 1] * 5), score=scores)

        with plotting.axes() as canvas:
            canvas.score_distribution(llr_data)
            axes = canvas.ax.figure.axes

        self.assertEqual(len(axes), 3)
        self.assertEqual([axis.get_xlabel() for axis in axes], ['feature 1', 'feature 2', 'feature 3'])
        self.assertEqual([axis.get_ylabel() for axis in axes], ['relative frequency', '', ''])

    def test_score_distribution_uses_saved_feature_names(self):
        """Saved score feature names are used as subplot x-axis labels."""
        scores = np.column_stack([np.arange(10, dtype=float), np.arange(10, dtype=float)[::-1]])
        llr_data = LLRData(
            features=np.zeros((10, 1)),
            hypothesis=np.array([0, 1] * 5),
            score=scores,
            score_feature_names=['first score', 'second score'],
        )

        with plotting.axes() as canvas:
            canvas.score_distribution(llr_data)
            axes = canvas.ax.figure.axes

        self.assertEqual(len(axes), 2)
        self.assertEqual([axis.get_xlabel() for axis in axes], ['first score', 'second score'])

    def test_score_distribution_rejects_mismatched_feature_names(self):
        """Mismatched saved score feature names raise an informative error."""
        llr_data = LLRData(
            features=np.zeros((10, 1)),
            hypothesis=np.array([0, 1] * 5),
            score=np.zeros((10, 2)),
            score_feature_names=['only one name'],
        )

        with self.assertRaises(ValueError), plotting.axes() as ax:
            plotting.score_distribution(ax, llr_data)


if __name__ == '__main__':
    unittest.main()

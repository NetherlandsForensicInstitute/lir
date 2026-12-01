import numpy as np

from lir.algorithms.llr_overestimation import calc_llr_overestimation
from lir.metrics import llr_misestimation


def test_llr_overestimation_metric():
    lnlr_mean = np.log(10**2)
    lnlr_sigma = np.sqrt(2 * lnlr_mean)

    # small perfect system
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(+lnlr_mean, lnlr_sigma, 100))
    lr_h2 = np.exp(rng.normal(-lnlr_mean, lnlr_sigma, 100))
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    np.testing.assert_almost_equal(0.1776465, llr_misestimation(llrs, y, seed=42))

    # big perfect system
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(+lnlr_mean, lnlr_sigma, 1000))
    lr_h2 = np.exp(rng.normal(-lnlr_mean, lnlr_sigma, 1000))
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    np.testing.assert_almost_equal(0.0713490, llr_misestimation(llrs, y, seed=42))

    # big shifted system
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(+lnlr_mean, lnlr_sigma, 1000) + np.log(10**1))
    lr_h2 = np.exp(rng.normal(-lnlr_mean, lnlr_sigma, 1000) + np.log(10**1))
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    np.testing.assert_almost_equal(0.9733113, llr_misestimation(llrs, y, seed=42))

    # big exaggerating system
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(+lnlr_mean, lnlr_sigma, 1000) * 3)
    lr_h2 = np.exp(rng.normal(-lnlr_mean, lnlr_sigma, 1000) * 3)
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    np.testing.assert_almost_equal(0.4804536, llr_misestimation(llrs, y, seed=42))


def test_llr_overestimation_interval():
    lnlr_mean = np.log(10**2)
    lnlr_sigma = np.sqrt(2 * lnlr_mean)

    # small system
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(+lnlr_mean, lnlr_sigma, 100))
    lr_h2 = np.exp(rng.normal(-lnlr_mean, lnlr_sigma, 100))
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    llr_overestimation_interval = calc_llr_overestimation(llrs, y, seed=42)[2]
    interval_width = llr_overestimation_interval[:, 1] - llr_overestimation_interval[:, 0]
    np.testing.assert_almost_equal(1.3241732, np.nanmean(np.abs(interval_width)))

    # big system
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(+lnlr_mean, lnlr_sigma, 1000))
    lr_h2 = np.exp(rng.normal(-lnlr_mean, lnlr_sigma, 1000))
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    llr_overestimation_interval = calc_llr_overestimation(llrs, y, seed=42)[2]
    interval_width = llr_overestimation_interval[:, 1] - llr_overestimation_interval[:, 0]
    np.testing.assert_almost_equal(0.5659320, np.nanmean(np.abs(interval_width)))

import numpy as np

from lir.algorithms.llr_overestimation import calc_llr_overestimation
from lir.data.models import LLRData
from lir.metrics import llr_misestimation


lnlr_mean = np.log(10**2)
lnlr_sigma = np.sqrt(2 * lnlr_mean)


def test_llr_overestimation_metric_small_perfect():
    # small perfect system
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(+lnlr_mean, lnlr_sigma, 100))
    lr_h2 = np.exp(rng.normal(-lnlr_mean, lnlr_sigma, 100))
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    llr_data = LLRData(features=llrs, hypothesis=y)
    np.testing.assert_almost_equal(0.1776465, llr_misestimation(llr_data, seed=42))


def test_llr_overestimation_metric_big_perfect():
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(+lnlr_mean, lnlr_sigma, 1000))
    lr_h2 = np.exp(rng.normal(-lnlr_mean, lnlr_sigma, 1000))
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    llr_data = LLRData(features=llrs, hypothesis=y)
    np.testing.assert_almost_equal(0.0713490, llr_misestimation(llr_data, seed=42))


def test_llr_overestimation_metric_big_shifted():
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(+lnlr_mean, lnlr_sigma, 1000) + np.log(10**1))
    lr_h2 = np.exp(rng.normal(-lnlr_mean, lnlr_sigma, 1000) + np.log(10**1))
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    llr_data = LLRData(features=llrs, hypothesis=y)
    np.testing.assert_almost_equal(0.9733113, llr_misestimation(llr_data, seed=42))


def test_llr_overestimation_metric_big_exaggerating():
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(+lnlr_mean, lnlr_sigma, 1000) * 3)
    lr_h2 = np.exp(rng.normal(-lnlr_mean, lnlr_sigma, 1000) * 3)
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    llr_data = LLRData(features=llrs, hypothesis=y)
    np.testing.assert_almost_equal(0.4804536, llr_misestimation(llr_data, seed=42))


def test_llr_overestimation_interval_small_perfect():
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(+lnlr_mean, lnlr_sigma, 100))
    lr_h2 = np.exp(rng.normal(-lnlr_mean, lnlr_sigma, 100))
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    llr_overestimation_interval = calc_llr_overestimation(llrs, y, seed=42)[2]
    interval_width = llr_overestimation_interval[:, 1] - llr_overestimation_interval[:, 0]
    np.testing.assert_almost_equal(1.3241732, np.nanmean(np.abs(interval_width)))


def test_llr_overestimation_interval_big_perfect():
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(+lnlr_mean, lnlr_sigma, 1000))
    lr_h2 = np.exp(rng.normal(-lnlr_mean, lnlr_sigma, 1000))
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    llr_overestimation_interval = calc_llr_overestimation(llrs, y, seed=42)[2]
    interval_width = llr_overestimation_interval[:, 1] - llr_overestimation_interval[:, 0]
    np.testing.assert_almost_equal(0.5659320, np.nanmean(np.abs(interval_width)))

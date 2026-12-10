import numpy as np

from lir.algorithms.llr_overlap import calc_llr_overlap
from lir.data.models import LLRData
from lir.metrics import llr_overlap


lnlr_mean = np.log(10**2)
lnlr_sigma = np.sqrt(2 * lnlr_mean)


def test_llr_overlap_metric_small_perfect():
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(+lnlr_mean, lnlr_sigma, 100))
    lr_h2 = np.exp(rng.normal(-lnlr_mean, lnlr_sigma, 100))
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    llr_data = LLRData(features=llrs, hypothesis=y)
    np.testing.assert_almost_equal(0.1141553, llr_overlap(llr_data, seed=42))


def test_llr_overlap_metric_big_perfect():
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(+lnlr_mean, lnlr_sigma, 1000))
    lr_h2 = np.exp(rng.normal(-lnlr_mean, lnlr_sigma, 1000))
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    llr_data = LLRData(features=llrs, hypothesis=y)
    np.testing.assert_almost_equal(0.1221646, llr_overlap(llr_data, seed=42))


def test_llr_overlap_metric_big_shifted():
    # a shift should not affect the overlap
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(+lnlr_mean, lnlr_sigma, 1000) + np.log(10**1))
    lr_h2 = np.exp(rng.normal(-lnlr_mean, lnlr_sigma, 1000) + np.log(10**1))
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    llr_data = LLRData(features=llrs, hypothesis=y)
    np.testing.assert_almost_equal(0.1221646, llr_overlap(llr_data, seed=42))


def test_llr_overlap_metric_big_exaggerating():
    # scaling should not affect the overlap
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(+lnlr_mean, lnlr_sigma, 1000) * 3)
    lr_h2 = np.exp(rng.normal(-lnlr_mean, lnlr_sigma, 1000) * 3)
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    llr_data = LLRData(features=llrs, hypothesis=y)
    np.testing.assert_almost_equal(0.1221646, llr_overlap(llr_data, seed=42))


def test_llr_overlap_metric_big_more_discriminating():
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(+2 * lnlr_mean, np.sqrt(2) * lnlr_sigma, 1000))
    lr_h2 = np.exp(rng.normal(-2 * lnlr_mean, np.sqrt(2) * lnlr_sigma, 1000))
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    llr_data = LLRData(features=llrs, hypothesis=y)
    np.testing.assert_almost_equal(0.0334068, llr_overlap(llr_data, seed=42))


def test_llr_overlap_metric_big_discrete():
    rng = np.random.default_rng(42)
    llr_h1 = rng.binomial(10, 0.5, 1000) - 3
    llr_h2 = rng.binomial(10, 0.5, 1000) - 7
    llrs = np.concatenate((llr_h1, llr_h2))
    y = np.concatenate((np.ones(len(llr_h1)), np.zeros(len(llr_h2))))
    llr_data = LLRData(features=llrs, hypothesis=y)
    np.testing.assert_almost_equal(0.2456567, llr_overlap(llr_data, seed=42))


def test_llr_overlap_metric_no_overlap():
    lr_h1 = np.full(100, 1e3)
    lr_h2 = np.full(100, 1e-3)
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    llr_data = LLRData(features=llrs, hypothesis=y)
    np.testing.assert_almost_equal(0, llr_overlap(llr_data, bw=[1e-2, 1e-2], seed=42))


def test_llr_overlap_metric_full_overlap():
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(0, np.sqrt(2) * lnlr_sigma, 1000))
    llrs = np.log10(np.concatenate((lr_h1, lr_h1)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h1))))
    llr_data = LLRData(features=llrs, hypothesis=y)
    np.testing.assert_almost_equal(0.9992412, llr_overlap(llr_data, seed=42))


def test_llr_overlap_metric_single_value():
    lr_h1 = np.full(100, 1e3)
    llrs = np.log10(np.concatenate((lr_h1, lr_h1)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h1))))
    llr_data = LLRData(features=llrs, hypothesis=y)
    np.testing.assert_almost_equal(np.nan, llr_overlap(llr_data, seed=42))


def test_llr_overlap_interval_small_perfect():
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(+lnlr_mean, lnlr_sigma, 100))
    lr_h2 = np.exp(rng.normal(-lnlr_mean, lnlr_sigma, 100))
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    llr_overlap_interval = calc_llr_overlap(llrs, y, seed=42)[1]
    interval_width = llr_overlap_interval[1] - llr_overlap_interval[0]
    np.testing.assert_almost_equal(0.1001198, np.nanmean(np.abs(interval_width)))


def test_llr_overlap_interval_big_perfect():
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(+lnlr_mean, lnlr_sigma, 1000))
    lr_h2 = np.exp(rng.normal(-lnlr_mean, lnlr_sigma, 1000))
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    llr_overlap_interval = calc_llr_overlap(llrs, y, seed=42)[1]
    interval_width = llr_overlap_interval[1] - llr_overlap_interval[0]
    np.testing.assert_almost_equal(0.0387566, np.nanmean(np.abs(interval_width)))


def test_llr_overlap_interval_big_more_discriminating():
    # big more-discriminating system
    rng = np.random.default_rng(42)
    lr_h1 = np.exp(rng.normal(+2 * lnlr_mean, np.sqrt(2) * lnlr_sigma, 1000))
    lr_h2 = np.exp(rng.normal(-2 * lnlr_mean, np.sqrt(2) * lnlr_sigma, 1000))
    llrs = np.log10(np.concatenate((lr_h1, lr_h2)))
    y = np.concatenate((np.ones(len(lr_h1)), np.zeros(len(lr_h2))))
    llr_overlap_interval = calc_llr_overlap(llrs, y, seed=42)[1]
    interval_width = llr_overlap_interval[1] - llr_overlap_interval[0]
    np.testing.assert_almost_equal(0.0206574, np.nanmean(np.abs(interval_width)))

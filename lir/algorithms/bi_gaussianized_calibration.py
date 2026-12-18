r"""
Bi-Gaussianized calibration.

This module implements the bi-Gaussianized calibration method of Morrison, Vegeer, and Borchert (2026):

Morrison G.S., Vegeer P., Borchert D. (2026). Bi-Gaussianized calibration revisited:
Reducing the potential for overstating strength of evidence.
Preprint at https://forensic-data-science.net/calibration-and-validation/#biGauss2026

The method calibrates uncalibrated log-likelihood-ratio scores to the scores of a
perfectly calibrated bi-Gaussian system, i.e. a system with

.. math::

    \\ln LR \\sim \\frac{1}{2} \\mathcal{N}\\left(-\\frac{\\sigma^2}{2}, \\sigma^2\\right)
    + \\frac{1}{2} \\mathcal{N}\\left(+\\frac{\\sigma^2}{2}, \\sigma^2\\right)

where :math:`\\sigma` is the standard deviation of each Gaussian component. The
target :math:`\\sigma` is derived from the log-likelihood-ratio cost (Cllr) of the
scores, estimated with ISJ-KDE (improved Sheather-Jones bandwidth selection with
Gaussian kernel density estimation). After the target is derived, an empirical
CDF of the training scores is mapped onto the CDF of the target bi-Gaussian
system, yielding calibrated (natural-log) likelihood ratios.

Before the calibrated likelihood ratios are returned, an optional beta-binomial
correction is applied to the target. The correction accounts for the uncertainty
of the same-source error rate (EER) given a finite number of same-source sources.
The prior is a uniform beta-binomial prior, with prior parameters
:math:`a = b = 1`.

The internal computations are performed on natural-log likelihood ratios. The
calibrated likelihood ratios that are returned are 10-base, consistent with the
other LiR calibrators.

The calibration is invariant under affine rescalings (positive scaling and
translation) of the input scores, so the input scores may be in any consistent
logarithmic base.
"""

import logging
import math
from typing import Self

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize_scalar
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn.neighbors import KernelDensity

from lir import Transformer
from lir.data.models import FeatureData, InstanceData, LLRData
from lir.util import check_type, ln_to_log10


LOG = logging.getLogger(__name__)


def _dct1(data: np.ndarray) -> np.ndarray:
    """
    Compute the type-I discrete cosine transform of a 1-dimensional array.

    The transform is computed with a weighted FFT, as in the reference
    implementation of the ISJ method of Botev, Grotowski, and Kroese (2010).

    Parameters
    ----------
    data : np.ndarray
        1-dimensional array of values.

    Returns
    -------
    np.ndarray
        1-dimensional array of real DCT coefficients, same length as `data`.
    """
    n = len(data)
    reordered = np.concatenate([data[0 : n - 1 : 2], data[n - 1 :: -2]])
    weight = np.empty(n, dtype=np.complex128)
    weight[0] = 1.0
    weight[1:] = 2.0 * np.exp(-1j * np.arange(1, n) * np.pi / (2.0 * n))
    return np.real(weight * np.fft.fft(reordered))


def _isj_fixed_point_residual(t: float, N: int, I_sq: np.ndarray, a2: np.ndarray) -> float:
    r"""
    Compute the fixed-point residual of the ISJ optimal diffusion time.

    The residual is :math:`t - t_{\\text{next}}(t)`, where :math:`t_{\\text{next}}` is the
    fixed-point iteration of the improved Sheather-Jones method of Botev,
    Grotowski, and Kroese (2010). The optimal diffusion time is the root of this
    residual.

    Parameters
    ----------
    t : float
        Current diffusion time.
    N : int
        Number of (effective) data points.
    I_sq : np.ndarray
        Squares of the integers 1 to n-1, where n is the grid size.
    a2 : np.ndarray
        Squared DCT coefficients (excluding the zeroth), halved.

    Returns
    -------
    float
        Fixed-point residual at `t`.
    """
    ell = 7
    f = 2.0 * (np.pi ** (2 * ell)) * np.sum((I_sq**ell) * a2 * np.exp(-I_sq * np.pi**2 * t))
    if f <= 0.0:
        return t - 1.0
    for s in range(ell - 1, 1, -1):
        K0 = math.prod(range(1, 2 * s, 2)) / math.sqrt(2.0 * math.pi)
        const = (1.0 + (1 / 2) ** (s + 0.5)) / 3.0
        time = (2.0 * const * K0 / (N * f)) ** (2.0 / (3.0 + 2 * s))
        f = 2.0 * np.pi ** (2 * s) * np.sum((I_sq**s) * a2 * np.exp(-I_sq * np.pi**2 * time))
    t_opt = (2.0 * N * math.sqrt(math.pi) * f) ** (-2.0 / 5)
    return t - t_opt


def isj_bandwidth(scores: np.ndarray) -> float:
    """
    Compute the improved Sheather-Jones (ISJ) bandwidth for a Gaussian kernel.

    Implements the diffusion-based ISJ method of Botev, Grotowski, and Kroese
    (2010), as used by MATLAB's `kde` function with `Bandwidth="plug-in"` in the
    reference implementation of bi-Gaussianized calibration (Morrison, Vegeer,
    and Borchert, 2026).

    Parameters
    ----------
    scores : np.ndarray
        1-dimensional array of finite scores.

    Returns
    -------
    float
        Bandwidth for a Gaussian kernel.

    Raises
    ------
    ValueError
        If the scores do not contain at least two distinct values.
    """
    x = np.asarray(scores, dtype=float).ravel()
    if x.size < 2:
        raise ValueError('ISJ bandwidth requires at least two scores')

    n_grid = 1024
    mn, mx = float(x.min()), float(x.max())
    if mn == mx:
        raise ValueError('ISJ bandwidth requires at least two distinct score values')

    # extend the data range by 10% on each side, as in the reference implementation
    rng = mx - mn
    min_ext = mn - 0.1 * rng
    max_ext = mx + 0.1 * rng
    range_ext = max_ext - min_ext

    # histogram of the scores on the extended grid
    xmesh = min_ext + np.arange(n_grid + 1) * (range_ext / n_grid)
    idx = np.clip(np.searchsorted(xmesh, x, side='right') - 1, 0, n_grid - 1)
    hist = np.bincount(idx, minlength=n_grid).astype(float)

    N = x.size
    initial = hist / hist.sum()
    a = _dct1(initial)
    I_sq = np.arange(1, n_grid, dtype=float) ** 2
    a2 = (a[1:] / 2.0) ** 2

    # solve the fixed-point equation for the optimal diffusion time
    try:
        tstar = brentq(lambda t: _isj_fixed_point_residual(t, N, I_sq, a2), 0.0, 0.1, xtol=1e-14)
    except ValueError:
        LOG.debug('ISJ fixed point not bracketed; using the analytic fallback bandwidth')
        tstar = 0.28 * N ** (-2.0 / 5)

    return (1.0 / 3.0) * math.sqrt(tstar) * range_ext


def cllr(lnlr_s: np.ndarray, lnlr_d: np.ndarray) -> float:
    r"""
    Compute the log-likelihood-ratio cost (Cllr).

    The Cllr is the mean of the log-likelihood-ratio penalties on the same-source
    (s) and different-source (d) scores, on a natural-log scale:

    .. math::

        \\text{Cllr} = \\frac{1}{2}
        \\left(
        \\text{mean}\\left[\\log_2\\left(1 + e^{-\\ln LR_s}\\right)\\right]
        + \\text{mean}\\left[\\log_2\\left(1 + e^{\\ln LR_d}\\right)\\right]
        \\right)

    Parameters
    ----------
    lnlr_s : np.ndarray
        Natural-log likelihood ratios of the same-source scores.
    lnlr_d : np.ndarray
        Natural-log likelihood ratios of the different-source scores.

    Returns
    -------
    float
        Cllr value.
    """
    lnlr_s = np.asarray(lnlr_s, dtype=float)
    lnlr_d = np.asarray(lnlr_d, dtype=float)
    penalties_s = logsumexp(np.stack([np.zeros(lnlr_s.shape), -lnlr_s]), axis=0) / np.log(2.0)
    penalties_d = logsumexp(np.stack([np.zeros(lnlr_d.shape), lnlr_d]), axis=0) / np.log(2.0)
    return float((penalties_s.mean() + penalties_d.mean()) / 2.0)


def sigma_to_Cllr(sigma: float) -> float:
    r"""
    Compute the Cllr of a perfectly calibrated bi-Gaussian system.

    The Cllr of a perfectly calibrated bi-Gaussian system with component
    standard deviation `sigma` is the expected penalty under the same-source
    distribution of the system, divided by :math:`\\log 2`:

    .. math::

        \\text{Cllr}(\\sigma) = \\frac{1}{\\log 2}
        \\int_{-\\infty}^{\\infty}
        \\varphi\\left(x; \\frac{\\sigma^2}{2}, \\sigma\\right)
        \\log\\left(1 + e^{-x}\\right) dx

    Parameters
    ----------
    sigma : float
        Standard deviation of a Gaussian component of the bi-Gaussian system.

    Returns
    -------
    float
        Cllr of the perfectly calibrated bi-Gaussian system.
    """

    def integrand(x: float) -> float:
        # log(1 + exp(-x)), evaluated with overflow protection
        log_term = -x + math.log1p(math.exp(x)) if x < -50.0 else math.log1p(math.exp(-x))
        return norm.pdf(x, sigma**2 / 2.0, sigma) * log_term

    value, _ = quad(integrand, -np.inf, np.inf, limit=400)
    return float(value / math.log(2.0))


def Cllr_to_sigma(Cllr: float, max_sigma: float = 12.0) -> float:
    """
    Compute the target standard deviation of a perfectly calibrated bi-Gaussian system.

    Inverts `sigma_to_Cllr` by minimizing the squared difference between the
    logarithms of the given Cllr value and the Cllr of the system, restricted to
    standard deviations between 0 and `max_sigma`.

    Parameters
    ----------
    Cllr : float
        Cllr value.
    max_sigma : float, optional
        Upper bound for the search interval. Default is 12.

    Returns
    -------
    float
        Standard deviation of the corresponding perfectly calibrated bi-Gaussian
        system. `inf` for a Cllr of 0, and 0 for a Cllr of 1 or larger.
    """
    if Cllr == 0.0:
        return float('inf')
    if Cllr >= 1.0:
        return 0.0

    def loss(sigma: float) -> float:
        return (math.log(Cllr) - math.log(sigma_to_Cllr(sigma))) ** 2

    result = minimize_scalar(loss, bounds=(0.0, max_sigma), method='bounded', options={'xatol': 1e-6})
    return float(result.x)


def sigma_to_EER(sigma: float) -> float:
    """
    Compute the equal error rate (EER) of a perfectly calibrated bi-Gaussian system.

    Parameters
    ----------
    sigma : float
        Standard deviation of a Gaussian component of the bi-Gaussian system.

    Returns
    -------
    float
        Equal error rate of the system.
    """
    return float(norm.cdf(-sigma / 2.0))


def EER_to_sigma(EER: float) -> float:
    """
    Compute the target standard deviation from an equal error rate (EER).

    Inverse of `sigma_to_EER`.

    Parameters
    ----------
    EER : float
        Equal error rate.

    Returns
    -------
    float
        Standard deviation of the corresponding perfectly calibrated bi-Gaussian system.
    """
    return float(-2.0 * norm.ppf(EER))


def beta_binomial_EER(EER: float, n_sources: int, a: float = 1.0) -> float:
    r"""
    Compute the beta-binomial corrected equal error rate.

    Treats the EER as a binomial proportion estimated from `n_sources` sources,
    with a beta prior with parameters `a` and `b = a` (by default a uniform
    prior, :math:`a = b = 1`). Returns the expected value of the posterior
    beta-binomial distribution:

    .. math::

        \\text{EER}^* = \\frac{n_s \\cdot \\text{EER} + a}{n_s + 2a}

    Parameters
    ----------
    EER : float
        Empirical equal error rate.
    n_sources : int
        Number of same-source sources.
    a : float, optional
        Prior parameter. The second prior parameter is :math:`b = a`.
        Default is 1 (uniform prior).

    Returns
    -------
    float
        Expected value of the posterior beta-binomial distribution.
    """
    return (n_sources * EER + a) / (n_sources + 2.0 * a)


def _gmm_cdf(x: np.ndarray | float, sigma: float) -> np.ndarray | float:
    r"""
    Compute the CDF of the target bi-Gaussian (Gaussian mixture) system.

    The target system is an equal-weight mixture of two Gaussians with means
    :math:`-\\sigma^2/2` and :math:`+\\sigma^2/2`, both with standard deviation
    :math:`\\sigma`.

    Parameters
    ----------
    x : np.ndarray | float
        Point(s) at which to evaluate the CDF.
    sigma : float
        Standard deviation of a Gaussian component.

    Returns
    -------
    np.ndarray | float
        CDF value(s) at `x`.
    """
    half_sigma2 = sigma**2 / 2.0
    return 0.5 * (norm.cdf(x, -half_sigma2, sigma) + norm.cdf(x, half_sigma2, sigma))


def _gmm_icdf(p: float, sigma: float, x0: float) -> float:
    """
    Compute the inverse CDF of the target bi-Gaussian (Gaussian mixture) system.

    Finds the root of ``_gmm_cdf(x, sigma) - p`` by bracketing around the
    starting value `x0`.

    Parameters
    ----------
    p : float
        Probability value in (0, 1).
    sigma : float
        Standard deviation of a Gaussian component.
    x0 : float
        Starting value for the search, used to bracket the root.

    Returns
    -------
    float
        Value x with ``_gmm_cdf(x, sigma) == p``.
    """

    def f(x: float) -> float:
        return float(_gmm_cdf(x, sigma) - p)

    return float(brentq(f, x0 - 200.0 * sigma, x0 + 200.0 * sigma, xtol=1e-10))


class BiGaussianizedCalibrator(Transformer):
    r"""
    Calibrate log-likelihood-ratio scores with bi-Gaussianized calibration.

    Implements the bi-Gaussianized calibration method of Morrison, Vegeer, and
    Borchert (2026). The uncalibrated scores are fit with ISJ-KDE (improved
    Sheather-Jones bandwidth selection, Gaussian kernel density estimation). The
    log-likelihood-ratio cost (Cllr) of the KDE-calibrated scores is converted to
    the target standard deviation of a perfectly calibrated bi-Gaussian system.
    The target is corrected with a beta-binomial correction of the same-source
    error rate, using a uniform prior (:math:`a = b = 1`). The training scores
    are then mapped, via their empirical CDF, onto the CDF of the target
    bi-Gaussian system, yielding calibrated likelihood ratios.

    The input scores may contain negative infinity values for different-source
    scores (e.g. when the underlying system assigns zero likelihood to the
    same-source hypothesis). Such values are treated as a point mass at the
    lowest finite training score. Negative infinity values are not allowed for
    same-source scores.

    Parameters
    ----------
    compression : float, optional
        Compression parameter :math:`\\gamma` (gamma). The minimum and maximum
        values of the empirical CDF of the training scores are set to
        :math:`\\gamma / n_s` and :math:`1 - \\gamma / n_s`, where :math:`n_s` is
        the number of same-source sources. Higher values move the calibrated
        likelihood ratios toward the neutral value of 0. A value of 0 removes
        the source-based compression, in which case the minimum and maximum CDF
        values are set to :math:`1/n` and :math:`1 - 1/n`, where :math:`n` is the
        total number of training scores. The value must be smaller than the
        number of same-source sources. Default is 1.

    Attributes
    ----------
    sigma_target : float | None
        Standard deviation of the target perfectly calibrated bi-Gaussian
        system, after the beta-binomial correction. Available after `fit`.
    """

    def __init__(self, compression: float = 1.0):
        if compression < 0.0:
            raise ValueError(f'compression must be 0 or larger; found: {compression}')
        self.compression = compression
        self.sigma_target: float | None = None
        self._score_to_cdf: PchipInterpolator | None = None
        self._cdf_to_lnlr: PchipInterpolator | None = None
        self._score_min: float | None = None
        self._score_max: float | None = None
        self._had_neg_inf: bool = False

    def fit(self, instances: InstanceData) -> Self:
        """
        Fit the calibrator on the training data.

        Parameters
        ----------
        instances : InstanceData
            Training instances, with uncalibrated log-likelihood-ratio scores and
            hypothesis labels. If `source_ids` are available, the number of
            unique sources is used for the beta-binomial correction; otherwise,
            the number of same-source instances is used.

        Returns
        -------
        Self
            Fitted calibrator.
        """
        instances = check_type(FeatureData, instances)
        instances = instances.replace_as(LLRData)

        lnlrs = instances.llrs
        y = instances.require_labels

        lnlr_s = lnlrs[y == 1]
        lnlr_d = lnlrs[y == 0]
        if lnlr_s.size == 0 or lnlr_d.size == 0:
            raise ValueError('both hypotheses must be represented in the training data')
        if np.any(np.isposinf(lnlrs)):
            raise ValueError('positive infinity values are not supported in the training data')
        if np.min(lnlr_s) < np.min(lnlr_d):
            raise ValueError(
                'the minimum value of the same-source scores is less than the minimum value '
                'of the different-source scores; there is probably something wrong with the data'
            )

        num_s = lnlr_s.size
        num_d = lnlr_d.size

        # number of same-source sources, for the beta-binomial correction
        if instances.source_ids is not None:
            num_sources = len(np.unique(instances.source_ids))
        else:
            LOG.warning('no source_ids available; using the number of same-source instances as number of sources')
            num_sources = num_s
        if self.compression >= num_sources:
            raise ValueError(
                f'the compression value is {self.compression} and the number of sources is {num_sources}; '
                'the compression value must be smaller than the number of sources'
            )

        # deal with any negative infinity values in the training scores
        neg_inf_d = np.isneginf(lnlr_d)
        neg_inf_s = np.isneginf(lnlr_s)
        self._had_neg_inf = bool(neg_inf_d.any() or neg_inf_s.any())
        if self._had_neg_inf:
            finite_all = np.concatenate([lnlr_d[~neg_inf_d], lnlr_s[~neg_inf_s]])
            if finite_all.size == 0:
                raise ValueError('all training scores are negative infinity')
            min_finite = float(finite_all.min())
            d_replaced = np.where(neg_inf_d, min_finite, lnlr_d)
            s_replaced = np.where(neg_inf_s, min_finite, lnlr_s)
            d_ex = lnlr_d[~neg_inf_d]
            s_ex = lnlr_s[~neg_inf_s]
        else:
            d_replaced, s_replaced = lnlr_d, lnlr_s
            d_ex, s_ex = lnlr_d, lnlr_s

        # fit ISJ-KDE and compute the Cllr of the KDE-calibrated scores
        bw_s = isj_bandwidth(s_replaced)
        bw_d = isj_bandwidth(d_replaced)
        LOG.debug(f'ISJ bandwidths: same-source: {bw_s}, different-source: {bw_d}')

        kde_s = KernelDensity(kernel='gaussian', bandwidth=bw_s).fit(s_replaced.reshape(-1, 1))
        kde_d = KernelDensity(kernel='gaussian', bandwidth=bw_d).fit(d_replaced.reshape(-1, 1))

        # evaluate the densities at the unique training score values
        all_replaced = np.concatenate([d_replaced, s_replaced])
        uniq_scores, inv = np.unique(all_replaced, return_inverse=True)
        uniq_scores = np.asarray(uniq_scores, dtype=np.float64)
        d_mask = np.concatenate([np.ones(num_d, dtype=bool), np.zeros(num_s, dtype=bool)])
        counts_d = np.bincount(inv[d_mask], minlength=uniq_scores.size)
        counts_s = np.bincount(inv[~d_mask], minlength=uniq_scores.size)

        ln_density_s = kde_s.score_samples(uniq_scores.reshape(-1, 1))
        ln_density_d = kde_d.score_samples(uniq_scores.reshape(-1, 1))
        lnlr_kde = ln_density_s - ln_density_d

        # Cllr of the KDE-calibrated scores; the penalties are averaged over all
        # training scores, using the counts per unique score value as weights
        penalties_s = logsumexp(np.stack([np.zeros(lnlr_kde.shape), -lnlr_kde]), axis=0) / np.log(2.0)
        penalties_d = logsumexp(np.stack([np.zeros(lnlr_kde.shape), lnlr_kde]), axis=0) / np.log(2.0)
        cllr_target = float((np.sum(penalties_s * counts_s) / num_s + np.sum(penalties_d * counts_d) / num_d) / 2.0)
        LOG.debug(f'target Cllr: {cllr_target}')

        # derive the target standard deviation of the perfectly calibrated bi-Gaussian system
        sigma = Cllr_to_sigma(cllr_target)
        LOG.debug(f'sigma before beta-binomial correction: {sigma}')

        # beta-binomial correction of the target, with a uniform prior (a = b = 1)
        eer = sigma_to_EER(sigma)
        eer_bb = beta_binomial_EER(eer, num_sources, a=1.0)
        self.sigma_target = EER_to_sigma(eer_bb)
        LOG.debug(f'sigma after beta-binomial correction: {self.sigma_target}')

        # build the empirical CDF of the training scores
        # with equal total weight of 0.5 for the same-source and different-source categories
        cdf_compression = self.compression / num_sources if self.compression > 0.0 else 1.0 / (num_s + num_d)

        prop_weight_d = (0.5 - cdf_compression) / (num_d - 1)
        prop_weight_s = (0.5 - cdf_compression) / num_s

        if self._had_neg_inf:
            all_ex = np.concatenate([d_ex, s_ex])
            order = np.argsort(all_ex, kind='stable')
            props = np.concatenate([np.full(d_ex.size, prop_weight_d), np.full(s_ex.size, prop_weight_s)])
            props_sorted = props[order]
            # fold the point mass of the negative infinity values into the lowest score
            props_sorted[0] = cdf_compression + neg_inf_d.sum() * prop_weight_d + neg_inf_s.sum() * prop_weight_s
            scores_sorted = all_ex[order]
        else:
            all_train = np.concatenate([d_replaced, s_replaced])
            order = np.argsort(all_train, kind='stable')
            props = np.concatenate([np.full(num_d, prop_weight_d), np.full(num_s, prop_weight_s)])
            props_sorted = props[order]
            props_sorted[0] = cdf_compression
            scores_sorted = all_train[order]

        cdf_empirical = np.cumsum(props_sorted)

        # map the empirical CDF onto the CDF of the target bi-Gaussian system
        sigma_target = self.sigma_target
        p_min = cdf_empirical[0]
        p_max = cdf_empirical[-1]
        x0_min = float(norm.ppf(p_min, -(sigma_target**2) / 2.0, sigma_target))
        x0_max = float(norm.ppf(p_max, sigma_target**2 / 2.0, sigma_target))
        lnlr_min = _gmm_icdf(p_min, sigma_target, x0_min)
        lnlr_max = _gmm_icdf(p_max, sigma_target, x0_max)

        lnlr_grid = np.linspace(lnlr_min, lnlr_max, 4 * (num_s + num_d))
        cdf_grid = np.asarray(_gmm_cdf(lnlr_grid, sigma_target))
        self._cdf_to_lnlr = PchipInterpolator(cdf_grid, lnlr_grid)

        # for the score-to-CDF mapping, use the CDF value of the last occurrence
        # of each unique score value
        pos = np.searchsorted(scores_sorted, uniq_scores, side='right') - 1
        cdf_empirical_unique = cdf_empirical[pos]
        self._score_to_cdf = PchipInterpolator(uniq_scores, cdf_empirical_unique)

        self._score_min = float(scores_sorted[0])
        self._score_max = float(scores_sorted[-1])

        return self

    def apply(self, instances: InstanceData) -> LLRData:
        """
        Calibrate the scores of the instances.

        Parameters
        ----------
        instances : InstanceData
            Instances to calibrate, with uncalibrated log-likelihood-ratio scores.

        Returns
        -------
        LLRData
            Calibrated likelihood-ratio data, with 10-base log-likelihood ratios.
        """
        if (
            self._score_to_cdf is None
            or self._cdf_to_lnlr is None
            or self._score_min is None
            or self._score_max is None
        ):
            raise ValueError('BiGaussianizedCalibrator.apply() called before fit')

        instances = check_type(FeatureData, instances)
        instances = instances.replace_as(LLRData)

        scores = instances.llrs.astype(float)
        limited = scores.copy()

        # replace negative infinity values with the lowest finite training score
        neg_inf = np.isneginf(limited)
        if neg_inf.any():
            if not self._had_neg_inf:
                raise ValueError(
                    'the instances contain negative infinity values, but the training data does not; '
                    'there is probably something wrong with the data'
                )
            limited[neg_inf] = self._score_min

        # clamp scores beyond the training range to the training range
        limited = np.clip(limited, self._score_min, self._score_max)

        cdf_test = self._score_to_cdf(limited)
        lnlr_test = self._cdf_to_lnlr(cdf_test)

        return instances.replace(features=ln_to_log10(lnlr_test).reshape(-1, 1))

from typing import Any, Protocol

import numpy as np
import sklearn

from lir.algorithms.isotonic_regression import IsotonicCalibrator
from lir.algorithms.llr_overestimation import calc_llr_overestimation
from lir.algorithms.llr_overlap import calc_llr_overlap
from lir.data.models import LLRData
from lir.util import Xy_to_Xn, logodds_to_odds


class MetricType(Protocol):
    """Type definition for metric calculations."""

    def __call__(self, llrdata: LLRData) -> float | None:
        """
        Call the metric.

        Parameters
        ----------
        llrdata : LLRData
            The input data.
        """
        ...


def cllr(llr_data: LLRData, h1_weight: float = 0.5) -> float:
    """
    Calculate a log likelihood ratio cost (C_llr) for a series of log likelihood ratios.

    Nico Brümmer and Johan du Preez, Application-independent evaluation of speaker detection, In: Computer Speech and
    Language 20(2-3), 2006.

    Parameters
    ----------
    llr_data : LLRData
        LLRs and their metadata, wrapped in an `LLRData` object.
    h1_weight : float, optional
        The relative weight of hypothesis H1, as a fraction of 1; H2 gets the remaining weight ``1 - h1_weight``.
        Defaults to 0.5, which weighs both hypotheses equally.

    Returns
    -------
    float
        CLLR, the log likelihood ratio cost.

    Examples
    --------
    The weight can also be set in the YAML configuration of an experiment:

    .. code-block:: yaml

        output:
          - method: metrics
            columns:
              - cllr
              - name: cllr_weighted
                method: cllr
                h1_weight: 0.9
    """
    if not 0 <= h1_weight <= 1:
        raise ValueError(f'expected `h1_weight` to be between 0 and 1; found: {h1_weight}')
    h2_weight = 1 - h1_weight

    llrs, y = llr_data.llrs, llr_data.require_labels

    lrs = logodds_to_odds(llrs)

    # ignore errors:
    #   divide -> ignore divide by zero
    #   over -> ignore scalar overflow
    with np.errstate(divide='ignore', over='ignore'):
        lrs0, lrs1 = Xy_to_Xn(lrs, y)
        if (h2_weight > 0 and len(lrs0) == 0) or (h1_weight > 0 and len(lrs1) == 0):
            return np.nan

        cllr0 = h2_weight * np.mean(np.log2(1 + lrs0)) if h2_weight > 0 else 0
        cllr1 = h1_weight * np.mean(np.log2(1 + 1 / lrs1)) if h1_weight > 0 else 0
        return float(cllr0 + cllr1)


def cllr_min(llr_data: LLRData, h1_weight: float = 0.5) -> float:
    """
    Estimate the discriminative power from a collection of log likelihood ratios.

    Parameters
    ----------
    llr_data : LLRData
        LLRs and their metadata, wrapped in an `LLRData` object.
    h1_weight : float, optional
        The relative weight of hypothesis H1, as a fraction of 1; H2 gets the remaining weight ``1 - h1_weight``.
        Defaults to 0.5, which weighs both hypotheses equally.

    Returns
    -------
    float
        CLLR_min, a measure of discrimination.
    """
    if not np.all(np.unique(llr_data.require_labels) == [0, 1]):
        return np.nan

    cal = IsotonicCalibrator()
    llrmin = cal.fit_apply(llr_data)

    return cllr(llrmin, h1_weight)


def cllr_cal(llr_data: LLRData, h1_weight: float = 0.5) -> float:
    """
    Calculate the difference between the C_llr before and after isotonic calibration.

    Parameters
    ----------
    llr_data : LLRData
        LLRs and their metadata, wrapped in an `LLRData` object.
    h1_weight : float, optional
        The relative weight of hypothesis H1, as a fraction of 1; H2 gets the remaining weight ``1 - h1_weight``.
        Defaults to 0.5, which weighs both hypotheses equally.

    Returns
    -------
    float
        CLLR_cal, the difference after isotonic calibration.
    """
    cllr_min_val = cllr_min(llr_data, h1_weight)
    cllr_val = cllr(llr_data, h1_weight)

    return cllr_val - cllr_min_val


def llr_misestimation(llr_data: LLRData, **kwargs: Any) -> float:
    """
    Calculate the LLR-misestimation: a metric for the consistency ('calibration') of an LR-system.

    The LLR-misestimation is the mean absolute value of the LLR-overestimation: the smaller the value, the better
    the consistency of the LR-system. A perfectly consistent LR-system has an LLR-misestimation of 0. A value of 1
    means that the system LRs have on average a factor 10 absolute mismatch with the empirical LRs. See
    :func:`lir.algorithms.llr_overestimation.calc_llr_overestimation` for more details.

    Parameters
    ----------
    llr_data : LLRData
        LLRs and their metadata, wrapped in an `LLRData` object.
    **kwargs : Any
        Additional keyword arguments forwarded to `calc_llr_overestimation`.

    Returns
    -------
    float
        Mean absolute value of the LLR-overestimation, or `np.nan` when unavailable.
    """
    llrs, y = llr_data.llrs, llr_data.require_labels
    _, _, _, misestimation = calc_llr_overestimation(llrs, y, **kwargs)
    if misestimation is not None:
        return misestimation
    else:
        return np.nan


def llr_overlap(llr_data: LLRData, **kwargs: Any) -> float:
    """
    Calculate the LLR-overlap: a metric for the discrimination of an LR-system.

    The LLR-overlap is the area under the pointwise minimum of the density functions of the H1-LLRs and H2-LLRs:
    the smaller the overlap, the better the discrimination of the LR-system. A perfectly discriminating/separating
    LR-system has an LLR-overlap of 0. An uninformative LR-system has an LLR-overlap of 1: the distributions of
    the H1-LLRs and H2-LLRs completely overlap, they are the same. See
    :func:`lir.algorithms.llr_overlap.calc_llr_overlap` for more details.

    Parameters
    ----------
    llr_data : LLRData
        LLRs and their metadata, wrapped in an `LLRData` object.
    **kwargs : Any
        Additional keyword arguments forwarded to `calc_llr_overlap`.

    Returns
    -------
    float
        Overlapping area of the distributions of H1-LLRs and H2-LLRs, or `np.nan` when the overlap cannot be
        calculated.
    """
    llrs, y = llr_data.llrs, llr_data.require_labels
    overlap = calc_llr_overlap(llrs, y, **kwargs)[0]
    if overlap is not None:
        return overlap
    else:
        return np.nan


def llr_upper_bound(llrs: LLRData) -> float | None:
    """
    Provide corresponding upper bound for provided LLR data.

    When an LLRData object contains an upper bound, return it. If not, return None.

    Parameters
    ----------
    llrs : LLRData
        LLRs and their metadata, wrapped in an `LLRData` object.

    Returns
    -------
    float | None
        The LLR upper bound, or `None`.
    """
    return llrs.llr_upper_bound


def llr_lower_bound(llrs: LLRData) -> float | None:
    """
    Provide corresponding lower bound for provided LLR data.

    When an LLRData object contains a lower bound, return it. If not, return None.

    Parameters
    ----------
    llrs : LLRData
        LLRs and their metadata, wrapped in an `LLRData` object.

    Returns
    -------
    float | None
        The LLR lower bound, or `None`.
    """
    return llrs.llr_lower_bound


def equal_error_rate(data: LLRData) -> float:
    """
    Calculate the Equal Error Rate (EER) from the ROC curve.

    The EER is the operating point where the True Positive Rate (TPR) equals
    the False Negative Rate (FNR).

    Parameters
    ----------
    data : LLRData
        LLRs and their metadata, wrapped in an `LLRData` object.

    Returns
    -------
    float
        The equal error rate.
    """
    hypothesis = data.require_labels
    fpr, tpr, _ = sklearn.metrics.roc_curve(hypothesis, data.llrs)
    fnr = 1 - tpr

    return fpr[np.nanargmin(np.absolute(fnr - fpr))]


def auc(data: LLRData) -> float:
    """
    Calculate the Area Under the Curve (AUC) of the ROC curve.

    Parameters
    ----------
    data : LLRData
        LLRs and their metadata, wrapped in an `LLRData` object.

    Returns
    -------
    float
        The area under the ROC curve (AUC score).
    """
    return sklearn.metrics.roc_auc_score(data.hypothesis, data.llrs)

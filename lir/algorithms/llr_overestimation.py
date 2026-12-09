from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from lir.algorithms.fiducial_distributions import calc_fiducial_density_functions
from lir.algorithms.invariance_bounds import IVBounder
from lir.data.models import LLRData


def plot_llr_overestimation(
    llrdata: LLRData,
    include_interval: bool = True,
    ax: plt.Axes = plt,  # type: ignore
    **kwargs: Any,
) -> None:
    """
    Plot LLR-overestimation as a function of the system LLR.

    The LLR-overestimation is defined as the log-10 of the ratio between
        (1) the system LRs; the outputs of the LR-system, and
        (2) the empirical LRs; the ratio's between the relative frequencies of the H1-LLRs and H2-LLRs.

    See documentation on :func:`calc_llr_overestimation` for more details on the LLR-overestimation.

    An interval around the LLR-overestimation can be calculated using fiducial distributions. The average absolute
    LLR-overestimation can be used as single metric.

    Parameters
    ----------
    llrdata : LLRData
        LLR data containing LLRs and ground-truth labels.
    include_interval : bool, optional
        Whether to include the fiducial interval in the plot or not.
    ax : plt.Axes, optional
        Matplotlib axes to plot into.
    **kwargs : Any
        Additional arguments passed to `calc_llr_overestimation` and/or `calc_fiducial_density_functions`.
    """
    llrs, y = llrdata.llrs, llrdata.hypothesis
    if y is None:
        raise ValueError('LLR-overestimation cannot be calculated: no labels available in the LLRData.')

    llr_grid, llr_overestimation, llr_interval, llr_misestimation = calc_llr_overestimation(llrs, y, **kwargs)
    if llr_grid is None or llr_overestimation is None or llr_interval is None or llr_misestimation is None:
        raise ValueError('LLR-overestimation could not be calculated: no overlap between H1- and H2-distributions.')

    # Make the LLR-overestimation plot
    label_text = 'misestimation = ' + str(np.round(llr_misestimation, 2))
    line = ax.plot(llr_grid, llr_overestimation, label=label_text)
    if include_interval:
        ax.plot(llr_grid, llr_interval, linestyle=':', color=line[0].get_color())
    ax.axhline(color='k', linestyle='dotted')
    ax.set_xlabel('log$_{10}$(system LR)')
    ax.set_ylabel('LLR-overestimation')
    ax.legend(loc='upper center')


def calc_llr_overestimation(
    llrs: np.ndarray,
    y: np.ndarray,
    bw: tuple[str | float, str | float] = ('silverman', 'silverman'),
    num_grid_points: int = 100,
    alpha: float = 0.05,
    num_fids: int = 1000,
    **kwargs: Any,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, float | None]:
    """
    Calculate LLR-overestimation of an LR-system.

    The LLR-overestimation is defined as the log-10 of the ratio between
    (1) the system LRs; the outputs of the LR-system, and
    (2) the empirical LRs; the ratio's between the relative frequencies of the H1-LLRs and H2-LLRs.

    - It quantifies the deviation from the requirement that 'the LR of the LR is the LR': the 'LR-consistency'.
    - For a perfect LR-system, the LLR-overestimation is 0: the system and empirical LRs are the same.
    - A positive LLR-overestimation indicates that the system LRs are too high, compared to the empirical LRs.
    - An LLR-overestimation of +1 indicates that the system LRs are too high by a factor of 10.
    - An LLR-overestimation of -1 indicates that the system LRs are too low by a factor of 10.
    - The relative frequencies are estimated by the median of smoothed fiducial distributions.
    - An interval around the LLR-overestimation can also be calculated using these fiducial distributions.
    - The average absolute LLR-overestimation (misestimation) can be used as single metric.
    - If the IV-bounds and data ranges do not overlap (or only in a single point), the LLR-overestimation
      cannot be determined and all `None` values are returned.

    Parameters
    ----------
    llrs : np.ndarray
        Log10 likelihood ratios as calculated by the LR system.
    y : np.ndarray
        Corresponding labels (0 for H2/Hd, 1 for H1/Hp).
    bw : tuple[str | float, str | float], optional
        Bandwidth specifications for KDEs of H1 and H2.
    num_grid_points : int, optional
        Number of grid points used when calculating the overestimation.
    alpha : float, optional
        Confidence level used for the interval.
    num_fids : int, optional
        Number of fiducial distributions to use; use 0 to skip the fiducial calculation entirely, in which case the
        best estimate, interval, and metric are returned as `None`.
    **kwargs : Any
        Additional arguments passed to `calc_fiducial_density_functions` (e.g. `seed`, `interp_type`, `poly_order`).

    Returns
    -------
    tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, float | None]
        Tuple of LLR grid, overestimation best estimate, overestimation interval, and overestimation metric;
        all `None` if the IV-bounds and data ranges do not overlap (or only in a single point).
    """
    # Calculate the extrapolation bounds; used as limits for the grid used to calculate the LLR-overestimation
    llr_min, llr_max = IVBounder().calculate_bounds(LLRData(features=llrs, hypothesis=y))
    if (llr_min is None) or (llr_max is None) or (llr_min >= llr_max):
        # There is no overlap between the H1- and H2-distributions: LR-systems properties cannot be determined.
        return None, None, None, None
    # Also take into account the lowest and highest data values per hypothesis
    llr_min = np.max((llr_min, np.min(llrs[y == 0]), np.min(llrs[y == 1])))
    llr_max = np.min((llr_max, np.max(llrs[y == 0]), np.max(llrs[y == 1])))
    if llr_min >= llr_max:
        # The IV-bounds and data ranges do not overlap (or only in a single point):
        # the LLR-overestimation cannot be determined.
        return None, None, None, None
    llr_grid = np.linspace(llr_min, llr_max, num_grid_points)
    if num_fids == 0:
        # No fiducial distributions: neither the best estimate nor the interval can be determined
        return llr_grid, None, None, None
    # Calculate smoothed pdf's and cdf's of fiducial distributions of the two observed LLR-sets
    pdfs_fid_h1, cdfs_fid_h1 = calc_fiducial_density_functions(llrs[y == 1], llr_grid, bw=bw[0], num_fids=num_fids, **kwargs)
    pdfs_fid_h2, cdfs_fid_h2 = calc_fiducial_density_functions(llrs[y == 0], llr_grid, bw=bw[1], num_fids=num_fids, **kwargs)
    # For the LLR-overestimation, first calculate the distributions of observed/empirical LRs
    pdfs_fid_h1[pdfs_fid_h1 == 0] = np.nan
    pdfs_fid_h2[pdfs_fid_h2 == 0] = np.nan
    lrs_empirical_fid = pdfs_fid_h1 / pdfs_fid_h2
    # Calculate percentiles of these distributions; allowing nans in some fiducial distributions, but not too many
    percentages = (100 * alpha / 2, 50, 100 * (1 - alpha / 2))
    lrs_empirical_interval = np.nanpercentile(lrs_empirical_fid, percentages, axis=1, method='hazen').transpose()
    too_many_nans = np.sum(np.isnan(lrs_empirical_fid), axis=1) > (0.05 * lrs_empirical_fid.shape[1])
    lrs_empirical_interval[too_many_nans, :] = np.nan
    # Do the conversion to the LLR-overestimation
    lrs_system = 10**llr_grid
    lrs_system_2d = np.tile(np.expand_dims(lrs_system, 1), (1, len(percentages)))
    llr_overest_ps = np.log10(lrs_system_2d / lrs_empirical_interval)
    llr_misestimation = np.nanmean(np.abs(llr_overest_ps[:, 1]))

    return llr_grid, llr_overest_ps[:, 1], llr_overest_ps[:, (0, 2)], llr_misestimation

from typing import Any

import numpy as np

from lir.algorithms.fiducial_distributions import calc_fiducial_density_functions


def calc_llr_overlap(
    llrs: np.ndarray,
    y: np.ndarray,
    bw: tuple[str | float, str | float] = ('silverman', 'silverman'),
    num_grid_points: int = 100,
    alpha: float = 0.05,
    **kwargs: Any,
) -> tuple[float, np.ndarray]:
    """
    Calculate the LLR-overlap of an LR-system.

    The LLR-overlap is the overlapping area of the probability density functions of the H1-LLRs and H2-LLRs.

    - It quantifies to what extent the LR-system can differentiate between the two hypotheses (discrimination).
    - For a perfectly separating system, the LLR-overlap is 0: the two distributions do not overlap at all.
    - An LLR-overlap of 1 indicates that the two distributions are completely the same, no discrimination is possible.
    - It is calculated as the integral of the pointwise minimum of the smoothed fiducial density functions of the
      H1-LLR and H2-LLR datasets.
    - The median of these distributions is used as best estimate; an interval can also be calculated.

    Parameters
    ----------
    llrs : np.ndarray
        Log10 likelihood ratios as calculated by the LR system.
    y : np.ndarray
        Corresponding labels (0 for H2/Hd, 1 for H1/Hp).
    bw : tuple[str | float, str | float], optional
        Bandwidth specifications for KDEs of H1 and H2.
    num_grid_points : int, optional
        Number of grid points used when calculating the overlap.
    alpha : float, optional
        Confidence level used for the interval.
    **kwargs : Any
        Additional arguments passed to `calc_fiducial_density_functions`.

    Returns
    -------
    tuple[float, np.ndarray]
        Tuple of LLR overlap best estimate, and overlap interval;
        `(np.nan, np.array([np.nan, np.nan]))` if the overlap cannot be determined
        (e.g. when one of the hypotheses has no data points, or the LLRs are constant or infinite).
    """
    # The overlap cannot be determined when one of the hypotheses has no data points, or the LLRs are constant
    # or infinite; return nan values in that case.
    finite_llrs = llrs[np.isfinite(llrs)]
    if (np.sum(y == 1) == 0) or (np.sum(y == 0) == 0) or (np.size(np.unique(finite_llrs)) < 2):
        return np.nan, np.array([np.nan, np.nan])
    # Calculate the LLR-overlap: integrate the area under the line defined by the lowest of the two distributions.
    # First find the grid point locations where there is a change in which of the two distributions is the lowest.
    # Generally, H1 is the lowest at the minimum LLR, H2 is the lowest at the maximum LLR, and there is one location
    # where the lowest distribution changes from H1 to H2 (typically around an LLR of 0). This is not necessarily always
    # the case, especially not for poor LR-systems and/or very small datasets.
    llr_grid = np.linspace(finite_llrs.min(), finite_llrs.max(), num_grid_points)
    # Calculate smoothed pdf's and cdf's of fiducial distributions of the two observed LLR-sets
    pdfs_fid_h1, cdfs_fid_h1 = calc_fiducial_density_functions(llrs[y == 1], llr_grid, bw=bw[0], **kwargs)
    pdfs_fid_h2, cdfs_fid_h2 = calc_fiducial_density_functions(llrs[y == 0], llr_grid, bw=bw[1], **kwargs)
    # Find out where the two distributions cross, and where which one is the lowest
    h1_below_h2 = (pdfs_fid_h1 < pdfs_fid_h2) * 1
    row_start = np.expand_dims(h1_below_h2[0,], 0)
    row_false = np.full(row_start.shape, False)
    h1_start = np.concatenate((row_start, (h1_below_h2[1:,] > h1_below_h2[:-1,]) * 1))
    h1_stop = np.concatenate((row_false, h1_below_h2[1:,] < h1_below_h2[:-1,])) * 1
    h2_stop = np.concatenate((row_false, h1_below_h2[1:,] > h1_below_h2[:-1,])) * 1
    h2_start = np.concatenate((1 - row_start, (h1_below_h2[1:,] < h1_below_h2[:-1,]) * 1))
    # The overlap equals the integral of the pointwise minimum of the two density functions. On the grid, that
    # minimum is one of the two densities; on each run where the same density is the minimum, its integral equals
    # the difference of the corresponding CDF between the run's end and start. Summing these CDF-differences over
    # all runs (h1_stop/h1_start and h2_stop/h2_start mark the run boundaries) therefore gives the overlap.
    # The last run is open-ended and closed by assuming both CDFs reach 1 at the right edge of the grid (hence +1).
    llr_overlaps = (
        np.sum(cdfs_fid_h1 * h1_stop - cdfs_fid_h1 * h1_start + cdfs_fid_h2 * h2_stop - cdfs_fid_h2 * h2_start, axis=0)
        + 1
    )
    # Calculate the desired percentiles
    percentages = (100 * alpha / 2, 50, 100 * (1 - alpha / 2))
    llr_overlap_ps = np.percentile(llr_overlaps, percentages, method='hazen')

    return llr_overlap_ps[1], llr_overlap_ps[[0, 2]]

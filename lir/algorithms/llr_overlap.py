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
) -> tuple[float | None, np.ndarray | None]:
    """
    Calculate the LLR-overlap of an LR-system.

    The LLR-overlap is the overlapping area of the probability density functions of the H1-LLRs and H2-LLRs.

    - It quantifies to what extent the LR-system can differentiate between the two hypotheses (discrimination).
    - For a perfectly separating system, the LLR-overlap is 0: the two distributions do not overlap at all.
    - An LLR-overlap of 1 indicates that the two distributions are completely the same, no discrimination is possible.
    - It is calculated based on smoothed fiducial distributions of the H1-LLR and H2-LLR datasets.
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
    tuple[float | None, np.ndarray | None]
        Tuple of LLR overlap best estimate, and overlap interval;
        or all `None` if the inputs do not allow the overlap to be calculated.

    Raises
    ------
    ValueError
        If the fiducial density functions cannot be calculated, for example because a bandwidth cannot be
        determined for the specified method.
    """
    # First check the input data: we need at least 2 LLR values, no infinite LLRs, and both hypotheses
    if np.unique(llrs).size < 2 or np.isinf(llrs).any() or np.unique(y).size != 2:
        return None, None
    # Calculate the LLR-overlap: integrate the area under the line defined by the lowest of the two distributions.
    # First find the grid point locations where there is a change in which of the two distributions is the lowest.
    # Generally, H1 is the lowest at the minimum LLR, H2 is the lowest at the maximum LLR, and there is one location
    # where the lowest distribution changes from H1 to H2 (typically around an LLR of 0). This is not necessarily always
    # the case, especially not for poor LR-systems and/or very small datasets.
    llr_grid = np.linspace(llrs.min(), llrs.max(), num_grid_points)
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
    # Get the overlap by summing over the differences in cumulative density functions between the end and start points.
    # It is assumed that both cdfs start at 0 and end at 1. The last +1 is needed to close the last part.
    llr_overlaps = (
        np.sum(cdfs_fid_h1 * h1_stop - cdfs_fid_h1 * h1_start + cdfs_fid_h2 * h2_stop - cdfs_fid_h2 * h2_start, axis=0)
        + 1
    )
    # Calculate the desired percentiles
    percentages = (100 * alpha / 2, 50, 100 * (1 - alpha / 2))
    llr_overlap_ps = np.percentile(llr_overlaps, percentages, method='hazen')

    return llr_overlap_ps[1], llr_overlap_ps[[0, 2]]

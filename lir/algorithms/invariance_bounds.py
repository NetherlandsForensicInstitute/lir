"""
Extrapolation bounds on LRs using the Invariance Verification method by Alberink et al. (2025).

References
----------
Alberink, I., Leegwater, J., Malmborg, J., Nordgaard, A., Sjerps, M., &
van der Ham, L. (2025). *A transparent method to determine limit values for
likelihood ratio systems*. Submitted for publication.
"""

import matplotlib.pyplot as plt
import numpy as np

from lir.bounding import LLRBounder
from lir.data.models import LLRData


def plot_invariance_delta_functions(
    llrdata: LLRData,
    llr_threshold_range: tuple[float, float] | None = None,
    step_size: float = 0.001,
    ax: plt.Axes | None = None,
) -> None:
    """
    Plot Invariance Verification delta functions and LR bounds.

    Parameters
    ----------
    llrdata : LLRData
        LLR data containing LLRs and ground-truth labels.
    llr_threshold_range : tuple[float, float] | None, optional
        Lower and upper limits for LLR thresholds to include in the figure.
    step_size : float, optional
        Required accuracy on a base-10 logarithmic scale.
    ax : plt.Axes | None, optional
        Matplotlib axes to plot into.
    """
    llrs, y = llrdata.llrs, llrdata.hypothesis
    if y is None:
        raise ValueError('Ground-truth labels are required to plot invariance delta functions.')

    if ax is None:
        _, ax = plt.subplots()

    if llr_threshold_range is None:
        llr_threshold_range = (np.min(llrs) - 0.5, np.max(llrs) + 0.5)

    llr_threshold = np.arange(*llr_threshold_range, step_size)

    lower_bound, upper_bound, delta_low, delta_high = calculate_invariance_bounds(llrdata, llr_threshold)

    # plot the delta-functions and the 0-line
    lower_llr = np.round(lower_bound, 2)
    upper_llr = np.round(upper_bound, 2)
    ax.plot(
        llr_threshold,
        delta_low,
        '--',
        label=r'$\Delta_{lower}$ is 0 at ' + str(lower_llr),
    )
    ax.plot(
        llr_threshold,
        delta_high,
        '-',
        label=r'$\Delta_{upper}$ is 0 at ' + str(upper_llr),
    )
    ax.axhline(color='k', linestyle='dotted')
    # Some more formatting
    ax.legend(loc='upper left')
    ax.set_xlabel('log10(LR)')
    ax.set_ylabel(r'$\Delta$-value')


def calculate_invariance_bounds(
    llrdata: LLRData,
    llr_threshold: np.ndarray | None = None,
    step_size: float = 0.001,
    substitute_extremes: tuple[float, float] = (-20, 20),
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """
    Return the upper and lower Invariance Verification bounds of the LRs.

    Parameters
    ----------
    llrdata : LLRData
        LLR data containing LLRs and ground-truth labels.
    llr_threshold : np.ndarray | None, optional
        Predefined LLR thresholds as candidate bounds.
    step_size : float, optional
        Required accuracy on a base-10 logarithmic scale.
    substitute_extremes : tuple[float, float], optional
        Substitute values for extreme LLRs; smaller and larger LLRs are clipped.

    Returns
    -------
    tuple[float, float, np.ndarray, np.ndarray]
        Lower bound, upper bound, lower delta function values, and upper delta function values.
    """
    llrs, y = llrdata.llrs, llrdata.hypothesis

    # remove LLRs that are too extreme by clipping them to the substitute extremes
    sanitized_llrs = llrs.copy()
    np.clip(sanitized_llrs, substitute_extremes[0], substitute_extremes[1], out=sanitized_llrs)

    # determine the range of LLRs to be considered
    if llr_threshold is None:
        llr_threshold_range = (min(0, np.min(sanitized_llrs)), max(0, np.max(sanitized_llrs)) + step_size)
        llr_threshold = np.arange(*llr_threshold_range, step_size)

    # calculate the two delta functions
    sanitized_llrdata = LLRData(features=sanitized_llrs.reshape(-1, 1), hypothesis=y)
    delta_low, delta_high = calculate_invariance_delta_functions(sanitized_llrdata, llr_threshold)

    # find the LLRs closest to LLR=0 where the functions become negative & convert them to LRs
    # if no negatives are found, use the maximum H1-LR in case of upper bound & minimum H2-LR in case of lower bound
    delta_high_negative = np.where(delta_high < 0)[0]
    if not any(delta_high_negative):
        upper_bound = np.max(sanitized_llrs[y == 1])
    else:
        upper_bound_index = max(delta_high_negative[0] - 1, 0)
        upper_bound = llr_threshold[upper_bound_index]

    delta_low_negative = np.where(delta_low < 0)[0]
    if not any(delta_low_negative):
        lower_bound = np.min(sanitized_llrs[y == 0])
    else:
        lower_bound_index = min(delta_low_negative[-1] + 1, len(llr_threshold) - 1)
        lower_bound = llr_threshold[lower_bound_index]

    # Check for bounds on the wrong side of 0 (or 1 in LR-space). This may occur for badly
    # performing LR systems, e.g. if the delta function is always below zero.
    lower_bound = float(min(lower_bound, 0.0))
    upper_bound = float(max(upper_bound, 0.0))

    return lower_bound, upper_bound, delta_low, delta_high


def calculate_invariance_delta_functions(llrdata: LLRData, llr_threshold: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate Invariance Verification delta functions for LRs at given thresholds.

    Parameters
    ----------
    llrdata : LLRData
        LLR data containing LLRs and ground-truth labels.
    llr_threshold : np.ndarray
        Threshold LLR values.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Lower and upper delta values evaluated for all thresholds.
    """
    llrs, y = llrdata.llrs, llrdata.hypothesis
    # fix the value used for the beta distributions at 1/2 (Jeffreys prior)
    beta_parameter = 1 / 2

    # for all possible llr_threshold values, count how many of the lrs are larger or equal to them for both h1 and h2
    # (count via searchsorted on sorted LLRs; equivalent to the pairwise `>=` comparison, but without building
    # an n_llrs x n_thresholds matrix)
    llrs_h1 = np.sort(llrs[y == 1])
    llrs_h2 = np.sort(llrs[y == 0])
    success_h1 = len(llrs_h1) - np.searchsorted(llrs_h1, llr_threshold, side='left')
    success_h2 = len(llrs_h2) - np.searchsorted(llrs_h2, llr_threshold, side='left')

    # use these as inputs for calculations of the probabilities
    prob_h1_above_grid = (success_h1 + beta_parameter) / (len(llrs_h1) + 2 * beta_parameter)
    prob_h2_above_grid = (success_h2 + beta_parameter) / (len(llrs_h2) + 2 * beta_parameter)
    prob_h1_below_grid = 1 - prob_h1_above_grid
    prob_h2_below_grid = 1 - prob_h2_above_grid

    # calculate the delta-functions for all the llr_threshold values
    delta_high = np.log10(prob_h1_above_grid) - np.log10(prob_h2_above_grid) - llr_threshold
    delta_low = llr_threshold - np.log10(prob_h1_below_grid) + np.log10(prob_h2_below_grid)

    return delta_low, delta_high


class IVBounder(LLRBounder):
    """
    Calculate Invariance Verification bounds for a given LR system.

    Class that, given an LR system, outputs the same LRs as the system but bounded by the Invariance Verification
    bounds as described in:
    A transparent method to determine limit values for Likelihood Ratio systems, by
    Ivo Alberink, Jeannette Leegwater, Jonas Malmborg, Anders Nordgaard, Marjan Sjerps, Leen van der Ham
    In: Submitted for publication in 2025.
    """

    def calculate_bounds(self, llrdata: LLRData) -> tuple[float | None, float | None]:
        """
        Calculate the Invariance Verification bounds.

        Parameters
        ----------
        llrdata : LLRData
            LLR data used to derive invariance bounds.

        Returns
        -------
        tuple[float | None, float | None]
            Lower and upper LLR bounds.
        """
        lower_llr_bound, upper_llr_bound = calculate_invariance_bounds(llrdata)[:2]
        return lower_llr_bound, upper_llr_bound

from typing import Literal

import numpy as np
from KDEpy import NaiveKDE
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter


def calc_fiducial_density_functions(
    data: np.ndarray,
    grid: np.ndarray,
    num_fids: int = 1000,
    seed: int = 0,
    interp_type: Literal['linear', 'nearest', 'nearest-up', 'zero', 'slinear', 'quadratic', 'cubic', 'previous', 'next']
    | int = 'linear',
    bw: str | float = 'silverman',
    poly_order: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate smoothed probability and cumulative density functions of fiducial distributions for a dataset.

    Parameters
    ----------
    data : np.ndarray
        One-dimensional array of data points.
    grid : np.ndarray
        One-dimensional array of equally spaced grid points, at which the densities will be evaluated.
    num_fids : int, optional
        Number of fiducial distributions to generate.
    seed : int, optional
        Random seed for fiducial sampling. Defaults to 0, for reproducibility.
    interp_type : str, optional
        Type of interpolation to use, when estimating values at grid points instead of data points.
    bw : str | float, optional
        KDE-like bandwidth specification; either a value or a method name (e.g. 'silverman').
    poly_order : int, optional
        Order of the polynomial used for Savitzky-Golay smoothing.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Density-function values evaluated on `grid`: probability densities, and cumulative densities.

    Raises
    ------
    ValueError
        If `data` has no finite values, if `grid` has fewer than two strictly increasing points, or if the bandwidth
        is too small for the given grid spacing.
    """
    # Validate the inputs; degenerate inputs would cause obscure errors further down
    data = data[np.isfinite(data)]  # non-finite data points lie beyond the finite data range; ignore them
    if np.size(data) == 0:
        raise ValueError('Data must contain at least one finite data point.')
    if np.size(grid) < 2 or np.any(np.diff(grid) <= 0):
        raise ValueError('Grid must contain at least two strictly increasing points.')
    # Generate cdfs of the fiducial distributions: sorted random draws from a uniform distribution
    rng = np.random.default_rng(seed)
    cdf_data = np.sort(rng.uniform(size=(len(data), num_fids)), axis=0)
    # To calculate with fiducial distribution of multiple datasets, they need to be available at specified grid points.
    # This is achieved using interpolation. During this step, already a first 'smoothing' of the distribution takes
    # place, depending on number of grid points. To support grid values far away from the data, we add data points with
    # probability 0 and 1 at low and high values. By adding two of them at each side, we can make sure that extrapolated
    # values are also 0 or 1.
    cdf_zero = np.zeros((2, num_fids))
    cdf_one = np.ones((2, num_fids))
    cdf_data = np.concatenate((cdf_zero, cdf_data, cdf_one), axis=0)
    data_low = data.min(keepdims=True) - 2 * data.std()
    data_high = data.max(keepdims=True) + 2 * data.std()
    data_sorted = np.concatenate((data_low - 1, data_low, np.sort(data), data_high, data_high + 1))
    # In case of duplicate data values, we only keep the last ones (with the highest cdf values)
    duplicates = np.append(data_sorted[:-1] == data_sorted[1:], False)
    data_sorted = np.delete(data_sorted, duplicates)
    cdf_data = np.delete(cdf_data, duplicates, 0)
    f_interp = interp1d(data_sorted, cdf_data, axis=0, kind=interp_type, fill_value='extrapolate')

    # Directly using these fiducial distributions results in rather noisy distribution percentile functions.
    # To remove noise, a Savitzky-Golay filtering will be used to smooth the functions later on during this calculation.
    # To try and limit edge-effects near the grid edges, an extended grid will be used. Half of the filter window will
    # be added at each side of the grid. The size (number of grid points) of the filter window is determined based on
    # the specified bandwidth and the grid point distance.
    # Use a KDE-method to calculate the bandwidth, if not specified as number directly.
    if isinstance(bw, str):
        # If a method is specified (no value), use it to determine the bandwidth based on the data within the grid only
        inrange_data = data[(data >= grid.min()) & (data <= grid.max())]
        # KDEpy's silverman rule warns and falls back to an arbitrary bandwidth when the IQR of the data is zero,
        # e.g. for discrete data with (many) duplicated values. In that case, use half the smallest nonzero
        # spacing between data values instead, which is a more data-driven choice and avoids the warning.
        if np.size(inrange_data) > 0 and (np.percentile(inrange_data, 75) - np.percentile(inrange_data, 25)) == 0:
            spacings = np.diff(np.unique(data))
            nonzero_spacings = spacings[spacings > 0]
            bw = float(np.min(nonzero_spacings) / 2) if np.size(nonzero_spacings) > 0 else 1.0
        else:
            bw = NaiveKDE(bw=bw).fit(inrange_data).bw
    else:
        bw = bw
    # Derive the window size from the KDE kernel bandwidth and the distance between two adjacent grid points
    half_window = int(2 * bw / np.diff(grid)[0])
    if half_window < 1:
        raise ValueError('Bandwidth is too small for the given grid spacing; reduce the bandwidth or grid size.')
    window_length = 2 * half_window + 1
    # Construct the extended grid based on the half window size; and calculate the cdfs at the grid by interpolation
    grid_diff = np.diff(grid[:2])[0]
    extension_left = np.linspace(grid[0] - half_window * grid_diff, grid[0] - grid_diff, half_window)
    extension_right = np.linspace(grid[-1] + grid_diff, grid[-1] + half_window * grid_diff, half_window)
    extended_grid = np.concatenate((extension_left, grid, extension_right))
    cdf_extended_grid = np.real(f_interp(extended_grid))
    # Set all shared inputs for the low-order Savitzky-Golay filtering
    kwargs = {'window_length': window_length, 'polyorder': poly_order, 'delta': grid_diff, 'axis': 0, 'mode': 'nearest'}
    # Calculate pdfs (1st derivative) or cdfs (no derivative), while also performing smoothing/noise-reduction
    pdf_extended_grid = savgol_filter(x=cdf_extended_grid, deriv=1, **kwargs)
    cdf_extended_grid = savgol_filter(x=cdf_extended_grid, deriv=0, **kwargs)
    # Ensure no probabilities below 0 are present, and no cumulative probabilities above 1
    pdf_extended_grid[pdf_extended_grid < 0] = 0
    cdf_extended_grid[cdf_extended_grid < 0] = 0
    cdf_extended_grid[cdf_extended_grid > 1] = 1
    pdf_grid = pdf_extended_grid[half_window:-half_window]
    cdf_grid = cdf_extended_grid[half_window:-half_window]

    return pdf_grid, cdf_grid

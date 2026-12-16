import numpy as np
import pytest

from lir.algorithms.fiducial_distributions import calc_fiducial_density_functions


def test_fiducial_density_functions():
    rng = np.random.default_rng(42)
    num_grid = 100
    num_fids = 500
    data = rng.normal(0, 1, 80)
    grid = np.linspace(-5, 5, num_grid)
    pdfs, cdfs = calc_fiducial_density_functions(data, grid, num_fids=num_fids)
    np.testing.assert_equal(pdfs.shape, (num_grid, num_fids))
    np.testing.assert_equal(cdfs.shape, (num_grid, num_fids))
    assert (pdfs >= 0).all()
    assert (cdfs >= 0).all()
    assert (cdfs <= 1).all()
    # The mean cdf should increase from near 0 to near 1
    mean_cdf = cdfs.mean(axis=1)
    assert mean_cdf[0] < 1e-8
    assert mean_cdf[-1] > 1 - 1e-8


def test_fiducial_density_functions_infinite_data():
    data = np.array([0.0, np.inf, 1.0])
    grid = np.linspace(-1, 2, 10)
    with pytest.raises(ValueError, match='infinite'):
        calc_fiducial_density_functions(data, grid)


def test_fiducial_density_functions_non_uniform_grid():
    data = np.array([0.0, 0.5, 1.0])
    grid = np.array([0.0, 0.5, 1.5])
    with pytest.raises(ValueError, match='equally spaced'):
        calc_fiducial_density_functions(data, grid)


def test_fiducial_density_functions_descending_grid():
    data = np.array([0.0, 0.5, 1.0])
    grid = np.linspace(1, 0, 10)
    with pytest.raises(ValueError, match='equally spaced'):
        calc_fiducial_density_functions(data, grid)


def test_fiducial_density_functions_num_fids():
    data = np.array([0.0, 0.5, 1.0])
    grid = np.linspace(0, 1, 10)
    with pytest.raises(ValueError, match='greater than zero'):
        calc_fiducial_density_functions(data, grid, num_fids=0)


def test_fiducial_density_functions_no_data_in_range():
    data = np.array([0.0, 0.5, 1.0])
    grid = np.linspace(2, 3, 10)
    with pytest.raises(ValueError, match='No data within range'):
        calc_fiducial_density_functions(data, grid)


def test_fiducial_density_functions_silverman_identical_values():
    # With a zero IQR (90% identical values) the Silverman bandwidth cannot be determined
    data = np.concatenate((np.full(900, 0.0), np.linspace(1, 5, 100)))
    grid = np.linspace(0, 5, 100)
    with pytest.raises(ValueError, match='Silverman'):
        calc_fiducial_density_functions(data, grid)


def test_fiducial_density_functions_seed():
    rng = np.random.default_rng(42)
    data = rng.normal(0, 1, 80)
    grid = np.linspace(-5, 5, 100)
    pdfs_a, cdfs_a = calc_fiducial_density_functions(data, grid, seed=42, num_fids=50)
    pdfs_b, cdfs_b = calc_fiducial_density_functions(data, grid, seed=42, num_fids=50)
    pdfs_c, cdfs_c = calc_fiducial_density_functions(data, grid, seed=43, num_fids=50)
    np.testing.assert_array_equal(pdfs_a, pdfs_b)
    np.testing.assert_array_equal(cdfs_a, cdfs_b)
    assert not np.array_equal(pdfs_a, pdfs_c)
    assert not np.array_equal(cdfs_a, cdfs_c)


def test_fiducial_density_functions_bandwidth_value():
    num_grid = 10
    num_fids = 50
    data = np.array([0.0, 0.5, 1.0])
    grid = np.linspace(0, 1, num_grid)
    pdfs, _ = calc_fiducial_density_functions(data, grid, bw=0.1, num_fids=num_fids)
    np.testing.assert_equal(pdfs.shape, (num_grid, num_fids))

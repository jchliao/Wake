import numpy as np
import pandas as pd
import pytest
from py_wake.shadow_models.suncalc import solar_position


def test_solar_position_basic():
    """Test basic solar position calculation"""
    latitude, longitude = 55.0, 12.0
    time_index = pd.DatetimeIndex(['2024-06-21 12:00:00'], tz='UTC')
    sun_vectors, solar_elevation = solar_position(
        time_index, latitude, longitude)

    assert sun_vectors.shape == (1, 1, 3)
    assert solar_elevation.shape == (1, 1, 2)
    assert np.all(np.abs(sun_vectors) <= 1)
    assert np.all((solar_elevation >= -90) & (solar_elevation <= 90))


def test_solar_position_multiple_times():
    """Test solar position for multiple timestamps"""
    latitude, longitude = 55.0, 12.0
    times = pd.date_range(
        '2024-06-21 00:00:00', '2024-06-21 23:59:59', freq='1h', tz='Europe/Copenhagen')
    sun_vectors, solar_elevation = solar_position(times, latitude, longitude)

    assert sun_vectors.shape == (1, 24, 3)
    assert solar_elevation.shape == (1, 24, 2)


def test_solar_position_array_inputs():
    """Test solar position with array inputs for latitude/longitude"""
    latitudes = np.array([55.0, 56.0])
    longitudes = np.array([12.0, 13.0])
    time = pd.Timestamp('2024-06-21 12:00:00', tz='UTC')

    sun_vectors, solar_elevation = solar_position(time, latitudes, longitudes)

    assert sun_vectors.shape == (2, 1, 3)
    assert solar_elevation.shape == (2, 1, 2)


def test_solar_position_edge_cases():
    """Test solar position at edge cases"""
    times = pd.DatetimeIndex(['2024-06-21 12:00:00'], tz='UTC')

    sun_vectors_north, solar_elevation_north = solar_position(times, 90.0, 0.0)
    sun_vectors_south, solar_elevation_south = solar_position(
        times, -90.0, 0.0)

    sun_vectors_east, solar_elevation_east = solar_position(times, 0.0, 180.0)
    sun_vectors_west, solar_elevation_west = solar_position(times, 0.0, -180.0)

    np.testing.assert_allclose(
        [[[0.00870134, -0.91717109,  0.39839864]]], sun_vectors_north, rtol=1e-6)
    np.testing.assert_allclose(
        [[[3.13210578, 0.40977028]]], solar_elevation_north, rtol=1e-6)
    np.testing.assert_allclose(
        [[[0.00873447,  0.92066241, -0.39026201]]], sun_vectors_south, rtol=1e-6)
    np.testing.assert_allclose(
        [[[0.00948687, -0.40091615]]], solar_elevation_south, rtol=1e-6)

    np.testing.assert_allclose(
        [[[-0.00886779,  0.4052723, -0.91415301]]], sun_vectors_east, rtol=1e-6)
    np.testing.assert_allclose(
        [[[6.26130773, -1.15341355]]], solar_elevation_east, rtol=1e-6)
    np.testing.assert_allclose(
        [[[-0.00886779,  0.4052723, -0.91415301]]], sun_vectors_west, rtol=1e-6)
    np.testing.assert_allclose(
        [[[6.26130773, -1.15341355]]], solar_elevation_west, rtol=1e-6)


def test_solar_position_input_validation():
    """Test input validation and error handling"""
    latitude, longitude = 55.0, 12.0

    with pytest.raises(ValueError):
        solar_position(pd.Timestamp(
            '2024-06-21 12:00:00', tz='UTC'), [55.0, 55.1], longitude)

    with pytest.raises(ValueError):
        solar_position(pd.Timestamp(
            '2024-06-21 12:00:00', tz='UTC'), 91.0, longitude)

    with pytest.raises(ValueError):
        solar_position(pd.Timestamp(
            '2024-06-21 12:00:00', tz='UTC'), latitude, 181.0)

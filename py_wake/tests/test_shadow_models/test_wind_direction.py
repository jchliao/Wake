import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
from py_wake.shadow_models.wind_direction import WindDirection


@pytest.fixture
def wind_direction_setup():
    """Setup basic WindDirection instance for testing"""
    dates = pd.date_range(start="2024-01-01", end="2024-01-02", freq="1h")
    time_series = pd.Series(dates)
    return WindDirection(time_series), dates


def test_initialization(wind_direction_setup):
    """Test WindDirection initialization"""
    wind_dir, dates = wind_direction_setup
    assert isinstance(wind_dir.time_series, pd.Series)
    assert wind_dir.n_points == len(dates)


def test_coordinate_conversion():
    """Test coordinate conversion methods"""
    # Test angle to cartesian
    angles = np.array([0, 90, 180, 270])
    cartesian = WindDirection._to_cartesian(angles)
    expected = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
    np.testing.assert_array_almost_equal(cartesian, expected)

    # Test cartesian to angle
    angles_back = WindDirection._to_angle(cartesian)
    np.testing.assert_array_almost_equal(angles, angles_back)


def test_uniform_direction(wind_direction_setup):
    """Test uniform direction generation"""
    wind_dir, _ = wind_direction_setup
    angle = 45.0

    # Test vector output
    vectors = wind_dir.uniform_direction(angle)
    assert vectors.shape == (wind_dir.n_points, 2)

    # Test angle output
    angles = wind_dir.uniform_direction(angle, return_angle=True)
    assert np.all(angles == angle)


def test_random_direction(wind_direction_setup):
    """Test random direction generation"""
    wind_dir, _ = wind_direction_setup

    # Test reproducibility with seed
    vectors1 = wind_dir.random_direction(seed=42)
    vectors2 = wind_dir.random_direction(seed=42)
    np.testing.assert_array_equal(vectors1, vectors2)

    # Test angle output
    angles = wind_dir.random_direction(seed=42, return_angle=True)
    assert np.all((angles >= 0) & (angles < 360))


def test_worst_case_direction(wind_direction_setup):
    """Test worst case direction calculation"""
    wind_dir, _ = wind_direction_setup

    # Create sample sun vectors
    sun_vectors = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0]])
    wind_dir.n_points = len(sun_vectors)  # Adjust for test

    # Test vector output
    vectors = wind_dir.worst_case_direction(sun_vectors)
    assert vectors.shape == (3, 2)

    # Test error for mismatched lengths
    with pytest.raises(ValueError):
        wind_dir.worst_case_direction(sun_vectors[:-1])


def test_probabilistic_direction(wind_direction_setup):
    """Test probabilistic direction generation"""
    wind_dir, _ = wind_direction_setup

    wd = np.array([0, 90, 180, 270])
    f = np.array([0.25, 0.25, 0.25, 0.25])

    # Test with seed for reproducibility
    vectors = wind_dir.probabilistic_direction(wd, f, seed=42)
    assert vectors.shape == (wind_dir.n_points, 2)

    # Test error for unequal sector widths
    with pytest.raises(ValueError):
        unequal_wd = np.array([0, 45, 180, 270])
        wind_dir.probabilistic_direction(unequal_wd, f)

    wd = np.array([0])
    f = np.array([1])

    vectors = wind_dir.probabilistic_direction(
        wd, f, seed=1234, return_angle=True)
    assert vectors.shape == (wind_dir.n_points,)


def test_custom_direction(wind_direction_setup):
    """Test custom direction function"""
    wind_dir, dates = wind_direction_setup

    def custom_func(times):
        return np.full(len(times), 45.0)

    angles = wind_dir.custom_direction(custom_func)
    assert len(angles) == len(dates)
    assert np.all(angles == 45.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--color=yes"])

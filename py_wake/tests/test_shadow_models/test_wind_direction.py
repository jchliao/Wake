import numpy as np
import pandas as pd
import pytest
from py_wake.shadow_models.wind_direction import WindDirection


@pytest.fixture
def time_series_data():
    return pd.to_datetime(pd.date_range("2024-01-01", periods=5, freq="h"))


@pytest.fixture
def wind_direction_setup(time_series_data):
    wind_dir = WindDirection(time_series_data)
    return wind_dir, time_series_data


def test_initialization(wind_direction_setup):
    wind_dir, dates = wind_direction_setup
    assert wind_dir.n_points == len(dates)
    pd.testing.assert_index_equal(wind_dir.time_series, dates)


def test_to_cartesian():
    angles = np.array([0, 90, 180, 270, 45])
    expected_vectors = np.array(
        [[1, 0], [0, 1], [-1, 0], [0, -1], [np.sqrt(2) / 2, np.sqrt(2) / 2]]
    )
    vectors = WindDirection._to_cartesian(angles)
    assert vectors.shape == (5, 2)
    assert np.allclose(vectors, expected_vectors)
    angle_single = np.array([90.0])
    expected_single = np.array([[0.0, 1.0]])
    vector_single = WindDirection._to_cartesian(angle_single)
    assert vector_single.shape == (1, 2)
    assert np.allclose(vector_single, expected_single)


def test_to_angle():
    vectors = np.array(
        [
            [1, 0],
            [0, 1],
            [-1, 0],
            [0, -1],
            [np.sqrt(2) / 2, np.sqrt(2) / 2],
            [0, 0],
        ]
    )
    expected_angles = np.array([0, 90, 180, 270, 45, 0])
    angles = WindDirection._to_angle(vectors)
    assert angles.shape == (6,)
    assert np.allclose(angles, expected_angles)
    vector_single = np.array([[0.0, 1.0]])
    expected_single = np.array([90.0])
    angle_single = WindDirection._to_angle(vector_single)
    assert angle_single.shape == (1,)
    assert np.allclose(angle_single, expected_single)


def test_uniform_direction_vectors(wind_direction_setup):
    wind_dir, dates = wind_direction_setup
    test_angle = 120.0
    vectors = wind_dir.uniform_direction(test_angle)
    assert vectors.shape == (wind_dir.n_points, 2)
    angles = WindDirection._to_angle(vectors)
    assert np.allclose(angles, test_angle)


def test_uniform_direction_angles(wind_direction_setup):
    wind_dir, dates = wind_direction_setup
    test_angle = 270.0
    angles = wind_dir.uniform_direction(test_angle, return_angle=True)
    assert angles.shape == (wind_dir.n_points,)
    assert np.allclose(angles, test_angle)


def test_random_direction_vectors(wind_direction_setup):
    wind_dir, dates = wind_direction_setup
    vectors1 = wind_dir.random_direction()
    assert vectors1.shape == (wind_dir.n_points, 2)
    angles1 = WindDirection._to_angle(vectors1)
    assert np.all((angles1 >= 0) & (angles1 < 360))
    vectors2 = wind_dir.random_direction()
    assert not np.allclose(vectors1, vectors2)
    seed = 42
    vectors_seed1 = wind_dir.random_direction(seed=seed)
    vectors_seed2 = wind_dir.random_direction(seed=seed)
    assert np.allclose(vectors_seed1, vectors_seed2)


def test_random_direction_angles(wind_direction_setup):
    wind_dir, dates = wind_direction_setup
    angles1 = wind_dir.random_direction(return_angle=True)
    assert angles1.shape == (wind_dir.n_points,)
    assert np.all((angles1 >= 0) & (angles1 < 360))
    angles2 = wind_dir.random_direction(return_angle=True)
    assert not np.allclose(angles1, angles2)
    seed = 123
    angles_seed1 = wind_dir.random_direction(seed=seed, return_angle=True)
    angles_seed2 = wind_dir.random_direction(seed=seed, return_angle=True)
    assert np.allclose(angles_seed1, angles_seed2)


def test_worst_case_direction_vectors(wind_direction_setup):
    wind_dir, dates = wind_direction_setup
    sun_vectors = np.array(
        [[1, 0, 0.5], [0, 1, 0.6], [-1, -1, 0.7], [0, 0, 0.8], [2, 0, 0.9]]
    )
    expected_vectors = np.array(
        [[1, 0], [0, 1], [-np.sqrt(2) / 2, -np.sqrt(2) / 2], [0, 0], [1, 0]]
    )
    vectors = wind_dir.worst_case_direction(sun_vectors)
    assert vectors.shape == (wind_dir.n_points, 2)
    assert np.allclose(vectors, expected_vectors)


def test_worst_case_direction_angles(wind_direction_setup):
    wind_dir, dates = wind_direction_setup
    sun_vectors = np.array(
        [[1, 0, 0.5], [0, 1, 0.6], [-1, -1, 0.7], [0, 0, 0.8], [0, -1, 0.9]]
    )
    expected_angles = np.array([0, 90, 225, 0, 270])
    angles = wind_dir.worst_case_direction(sun_vectors, return_angle=True)
    assert angles.shape == (wind_dir.n_points,)
    assert np.allclose(angles, expected_angles)


def test_worst_case_direction_value_error(wind_direction_setup):
    wind_dir, dates = wind_direction_setup
    sun_vectors_wrong_len = np.array([[1, 0, 0.5], [0, 1, 0.6]])
    with pytest.raises(
        ValueError, match="Sun vectors length must match time series length"
    ):
        wind_dir.worst_case_direction(sun_vectors_wrong_len)


def test_probabilistic_direction_vectors(wind_direction_setup):
    wind_dir, dates = wind_direction_setup
    wd = np.array([0, 90, 180, 270])
    f = np.array([0.1, 0.4, 0.1, 0.4])
    seed = 99
    vectors1 = wind_dir.probabilistic_direction(wd, f, seed=seed)
    assert vectors1.shape == (wind_dir.n_points, 2)
    vectors2 = wind_dir.probabilistic_direction(wd, f, seed=seed)
    assert np.allclose(vectors1, vectors2)
    angles = WindDirection._to_angle(vectors1)
    assert np.all((angles >= -45) & (angles < 360 + 45))
    vectors_no_seed1 = wind_dir.probabilistic_direction(wd, f)
    vectors_no_seed2 = wind_dir.probabilistic_direction(wd, f)
    assert not np.allclose(vectors_no_seed1, vectors_no_seed2)
    f_not_normalized = np.array([1, 4, 1, 4])
    vectors_norm = wind_dir.probabilistic_direction(
        wd, f_not_normalized, seed=seed
    )
    assert np.allclose(vectors1, vectors_norm)


def test_probabilistic_direction_angles(wind_direction_setup):
    wind_dir, dates = wind_direction_setup
    wd = np.array([0, 120, 240])
    f = np.array([0.5, 0.25, 0.25])
    seed = 101
    angles1 = wind_dir.probabilistic_direction(
        wd, f, seed=seed, return_angle=True
    )
    assert angles1.shape == (wind_dir.n_points,)
    angles2 = wind_dir.probabilistic_direction(
        wd, f, seed=seed, return_angle=True
    )
    assert np.allclose(angles1, angles2)
    assert np.all((angles1 >= -60) & (angles1 < 360 + 60))
    angles_no_seed1 = wind_dir.probabilistic_direction(
        wd, f, return_angle=True
    )
    angles_no_seed2 = wind_dir.probabilistic_direction(
        wd, f, return_angle=True
    )
    assert not np.allclose(angles_no_seed1, angles_no_seed2)


def test_probabilistic_direction_single_sector(wind_direction_setup):
    wind_dir, dates = wind_direction_setup
    wd = np.array([180])
    f = np.array([1.0])
    seed = 50
    angles = wind_dir.probabilistic_direction(
        wd, f, seed=seed, return_angle=True
    )
    assert angles.shape == (wind_dir.n_points,)
    assert np.all((angles >= 0) & (angles < 360))
    angles2 = wind_dir.probabilistic_direction(
        wd, f, seed=seed, return_angle=True
    )
    assert np.allclose(angles, angles2)
    vectors = wind_dir.probabilistic_direction(
        wd, f, seed=seed, return_angle=False
    )
    assert vectors.shape == (wind_dir.n_points, 2)
    vectors2 = wind_dir.probabilistic_direction(
        wd, f, seed=seed, return_angle=False
    )
    assert np.allclose(vectors, vectors2)


def test_probabilistic_direction_value_error(wind_direction_setup):
    wind_dir, dates = wind_direction_setup
    wd_unequal = np.array([0, 90, 200, 270])
    f = np.array([0.25, 0.25, 0.25, 0.25])
    with pytest.raises(
        ValueError, match="All sectors must have the same width"
    ):
        wind_dir.probabilistic_direction(wd_unequal, f)


def test_custom_direction(wind_direction_setup):
    wind_dir, dates = wind_direction_setup

    def custom_func(times: pd.Series) -> np.ndarray:
        return np.array([(t.hour * 15.0) % 360 for t in times])

    angles = wind_dir.custom_direction(custom_func)
    assert len(angles) == len(dates)
    expected_angles = np.array([(t.hour * 15.0) % 360 for t in dates])
    assert np.allclose(angles, expected_angles)

    def custom_func_vectors(times: pd.Series) -> np.ndarray:
        return np.full((len(times), 2), [np.sqrt(2) / 2, np.sqrt(2) / 2])

    vectors = wind_dir.custom_direction(custom_func_vectors)
    assert vectors.shape == (len(dates), 2)
    assert np.allclose(
        vectors, np.full((len(dates), 2), [np.sqrt(2) / 2, np.sqrt(2) / 2])
    )

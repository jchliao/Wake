from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from py_wake.flow_map import HorizontalGrid, Points, XYGrid
from py_wake.shadow_models.shadow import ShadowModel
from py_wake.shadow_models.shadow_base import ShadowMap, ShadowResult


def test_shadow_model_init(shadow_model):
    assert shadow_model.src_crs == "EPSG:4326"
    assert shadow_model.freq == 1.0


def test_shadow_tracing(shadow_model):
    rec_x = np.array([12.1])
    rec_y = np.array([55.1])
    rec_z = np.array([0])
    wind_dir = np.array([[1, 0, 0]])
    sun_vectors = np.array([[0, 1, 0.5]])
    rotor_shadow, tower_shadow = shadow_model.shadow_tracing(
        rec_x,
        rec_y,
        rec_z,
        wind_dir,
        sun_vectors,
        mode="both",
        time_batch_size=100,
        receptor_batch_size=100,
        turbine_batch_size=1,
    )
    assert isinstance(rotor_shadow, np.ndarray)
    assert isinstance(tower_shadow, np.ndarray)


def test_grid_calculations(shadow_model):
    grid = XYGrid(x=np.linspace(11.9, 12.1, 3),
                  y=np.linspace(54.9, 55.1, 3), h=0)
    result = shadow_model.run(grid=grid)
    assert isinstance(result.dataset, xr.Dataset)


def test_error_conditions():
    time = pd.date_range("2024-01-01", "2024-01-02", freq="1h", tz="UTC")
    with pytest.raises(ValueError, match="Only EPSG:4326"):
        ShadowModel(
            src_x=[12.0],
            src_y=[55.0],
            src_h=100,
            turbine_diameter=90,
            tower_diameter=5,
            time=time,
            wind_direction=[0],
            src_crs="EPSG:3857",
        )
    with pytest.raises(ValueError, match="hub height cannot be less"):
        ShadowModel(
            src_x=[12.0],
            src_y=[55.0],
            src_h=40,
            turbine_diameter=90,
            tower_diameter=5,
            time=time,
            wind_direction=[0],
        )


SRC_X = [12.0]
SRC_Y = [55.0]
SRC_H = 100
TURBINE_D = 90
TOWER_D = 5
DEFAULT_TIME = pd.date_range(
    "2024-01-01 10:00", "2024-01-01 14:00", freq="1h", tz="UTC"
)
DEFAULT_WD = [0] * len(DEFAULT_TIME)


@pytest.fixture
def default_time():
    return pd.date_range("2024-01-01 10:00", "2024-01-01 14:00", freq="1h", tz="UTC")


@pytest.fixture
def default_wd(default_time):
    return np.zeros(len(default_time))


@pytest.fixture
def shadow_model(default_time, default_wd):
    return ShadowModel(
        src_x=SRC_X,
        src_y=SRC_Y,
        src_h=SRC_H,
        turbine_diameter=TURBINE_D,
        tower_diameter=TOWER_D,
        time=default_time,
        wind_direction=default_wd,
        src_crs="EPSG:4326",
    )


def test_shadow_model_init_defaults(shadow_model):
    """Tests default initializations and basic properties."""
    assert shadow_model.src_crs == "EPSG:4326"
    assert shadow_model.freq == 1.0
    assert len(shadow_model.turbine_dir_vector) == len(shadow_model.time)
    np.testing.assert_array_equal(shadow_model.src_z, [SRC_H])


def test_init_single_time_step():
    """Tests initialization with a single timestamp."""
    time_single = pd.DatetimeIndex(["2024-01-01 12:00"], tz="UTC")
    wd_single = [0]
    sm = ShadowModel(
        src_x=SRC_X,
        src_y=SRC_Y,
        src_h=SRC_H,
        turbine_diameter=TURBINE_D,
        tower_diameter=TOWER_D,
        time=time_single,
        wind_direction=wd_single,
    )
    assert sm.freq == np.inf
    assert len(sm.turbine_dir_vector) == 1


def test_init_time_without_tz():
    """Tests initialization localizes time to UTC if no timezone is provided."""
    time_no_tz = pd.date_range("2024-01-01", "2024-01-02", freq="1h")
    wd = np.zeros(len(time_no_tz))
    sm = ShadowModel(
        src_x=SRC_X,
        src_y=SRC_Y,
        src_h=SRC_H,
        turbine_diameter=TURBINE_D,
        tower_diameter=TOWER_D,
        time=time_no_tz,
        wind_direction=wd,
    )
    assert sm.time.tz is not None
    assert str(sm.time.tz) == "UTC"


def test_init_inconsistent_time_freq():
    """Tests error on inconsistent time frequencies."""
    time_inconsistent = pd.DatetimeIndex(
        ["2024-01-01 12:00", "2024-01-01 13:00", "2024-01-01 15:00"], tz="UTC"
    )
    wd = np.zeros(len(time_inconsistent))
    with pytest.raises(ValueError, match="Inconsistent sampling rate"):
        ShadowModel(
            src_x=SRC_X,
            src_y=SRC_Y,
            src_h=SRC_H,
            turbine_diameter=TURBINE_D,
            tower_diameter=TOWER_D,
            time=time_inconsistent,
            wind_direction=wd,
        )


def test_init_custom_elevation():
    """Tests initialization with a custom elevation function."""

    def custom_elev_func(x, y):
        return np.array(x) * 0 + 10

    sm = ShadowModel(
        src_x=SRC_X,
        src_y=SRC_Y,
        src_h=SRC_H,
        turbine_diameter=TURBINE_D,
        tower_diameter=TOWER_D,
        time=DEFAULT_TIME,
        wind_direction=DEFAULT_WD,
        elevation_function=custom_elev_func,
    )
    np.testing.assert_array_equal(sm.src_z, [SRC_H + 10])


def test_init_error_conditions():
    """Tests initialization value errors (already partially covered in user's test)."""
    with pytest.raises(ValueError, match="Only EPSG:4326"):
        ShadowModel(
            src_x=SRC_X,
            src_y=SRC_Y,
            src_h=SRC_H,
            turbine_diameter=TURBINE_D,
            tower_diameter=TOWER_D,
            time=DEFAULT_TIME,
            wind_direction=DEFAULT_WD,
            src_crs="EPSG:3857",
        )
    with pytest.raises(ValueError, match="hub height cannot be less"):
        ShadowModel(
            src_x=SRC_X,
            src_y=SRC_Y,
            src_h=40,
            turbine_diameter=TURBINE_D,
            tower_diameter=TOWER_D,
            time=DEFAULT_TIME,
            wind_direction=DEFAULT_WD,
        )


def _create_calc_inputs(
    n_src=1,
    n_rec=1,
    n_times=1,
    rec_pos=[100, 0, 0],
    sun_pos=[0, 1, 0.1],
    wind_dir=[0, -1, 0],
):
    lines_3d = np.array([[list(rec_pos)] * n_rec] * n_src)
    batch_wind_dir = np.array([list(wind_dir)] * n_times)
    batch_sun_vectors = np.array([[list(sun_pos)] * n_times] * n_src)
    src_D = np.array([TURBINE_D] * n_src)
    tower_D = np.array([TOWER_D] * n_src)
    tower_H = np.array([SRC_H] * n_src)
    return lines_3d, batch_wind_dir, batch_sun_vectors, src_D, tower_D, tower_H


REC_X_CLOSE = [12.01]
REC_Y_CLOSE = [55.0]
REC_Z_GROUND = [0]


def test_shadow_tracing_modes(shadow_model):
    """Tests shadow_tracing with different modes."""
    longitude, latitude = shadow_model.src_converter.to_wgs84()
    from py_wake.shadow_models.suncalc import solar_position

    sun_vectors, _ = solar_position(shadow_model.time, latitude, longitude)
    sun_vectors = sun_vectors[0]
    wind_dir = shadow_model.turbine_dir_vector
    rotor_s, tower_s = shadow_model.shadow_tracing(
        np.array(REC_X_CLOSE),
        np.array(REC_Y_CLOSE),
        np.array(REC_Z_GROUND),
        wind_dir,
        sun_vectors,
        mode="rotor",
        time_batch_size=2,
        receptor_batch_size=1,
        turbine_batch_size=1,
    )
    assert isinstance(rotor_s, np.ndarray)
    assert tower_s is None
    assert rotor_s.shape == (1, 1, len(shadow_model.time))
    rotor_s, tower_s = shadow_model.shadow_tracing(
        np.array(REC_X_CLOSE),
        np.array(REC_Y_CLOSE),
        np.array(REC_Z_GROUND),
        wind_dir,
        sun_vectors,
        mode="tower",
        time_batch_size=2,
        receptor_batch_size=1,
        turbine_batch_size=1,
    )
    assert rotor_s is None
    assert isinstance(tower_s, np.ndarray)
    assert tower_s.shape == (1, 1, len(shadow_model.time))
    rotor_s, tower_s = shadow_model.shadow_tracing(
        np.array(REC_X_CLOSE),
        np.array(REC_Y_CLOSE),
        np.array(REC_Z_GROUND),
        wind_dir,
        sun_vectors,
        mode="both",
        time_batch_size=10,
        receptor_batch_size=10,
        turbine_batch_size=10,
    )
    assert isinstance(rotor_s, np.ndarray)
    assert isinstance(tower_s, np.ndarray)
    assert rotor_s.shape == (1, 1, len(shadow_model.time))
    assert tower_s.shape == (1, 1, len(shadow_model.time))
    rotor_s_c, tower_s_c = shadow_model.shadow_tracing(
        np.array(REC_X_CLOSE),
        np.array(REC_Y_CLOSE),
        np.array(REC_Z_GROUND),
        wind_dir,
        sun_vectors,
        mode="combined",
        time_batch_size=10,
        receptor_batch_size=10,
        turbine_batch_size=10,
    )
    assert isinstance(rotor_s_c, np.ndarray)
    assert isinstance(tower_s_c, np.ndarray)


GRID_X = np.linspace(11.9, 12.1, 3)
GRID_Y = np.linspace(54.9, 55.1, 3)
GRID_H = 0
POINTS_X = np.array([11.95, 12.05])
POINTS_Y = np.array([55.05, 54.95])
POINTS_H = 0


@pytest.mark.parametrize("mode", ["rotor", "tower", "both", "combined"])
def test_run_horizontal_grid(shadow_model, mode):
    """Tests run with HorizontalGrid and various modes."""
    grid = HorizontalGrid(x=GRID_X, y=GRID_Y, h=GRID_H)
    result = shadow_model.run(grid=grid, mode=mode)
    assert isinstance(result, ShadowMap)
    assert isinstance(result.dataset, xr.Dataset)
    assert "x" in result.dataset.coords
    assert "y" in result.dataset.coords
    assert "time" in result.dataset.coords
    assert "wt" in result.dataset.coords
    assert result.dataset.attrs["mode"] == mode
    assert result.dataset.attrs["result_type"] == "ShadowMap"
    if mode == "rotor":
        assert "Rotor shadow" in result.dataset.data_vars
        assert "Tower shadow" not in result.dataset.data_vars
        assert "Combined shadow" not in result.dataset.data_vars
    elif mode == "tower":
        assert "Rotor shadow" not in result.dataset.data_vars
        assert "Tower shadow" in result.dataset.data_vars
        assert "Combined shadow" not in result.dataset.data_vars
    elif mode == "both":
        assert "Rotor shadow" in result.dataset.data_vars
        assert "Tower shadow" in result.dataset.data_vars
        assert "Combined shadow" not in result.dataset.data_vars
    elif mode == "combined":
        assert "Rotor shadow" not in result.dataset.data_vars
        assert "Tower shadow" not in result.dataset.data_vars
        assert "Combined shadow" in result.dataset.data_vars


@pytest.mark.parametrize("mode", ["rotor", "tower", "both", "combined"])
def test_run_points_grid(shadow_model, mode):
    """Tests run with Points grid and various modes."""
    grid = Points(x=POINTS_X, y=POINTS_Y, h=[POINTS_H] * 2)
    result = shadow_model.run(grid=grid, mode=mode)
    assert isinstance(result, ShadowResult)
    assert isinstance(result.dataset, xr.Dataset)
    assert "rec" in result.dataset.coords
    assert "time" in result.dataset.coords
    assert "wt" in result.dataset.coords
    assert result.dataset.attrs["mode"] == mode
    assert result.dataset.attrs["result_type"] == "ShadowResult"
    assert len(result.dataset.coords["rec"]) == len(POINTS_X)
    if mode == "rotor":
        assert "Rotor shadow" in result.dataset.data_vars
        assert "Tower shadow" not in result.dataset.data_vars
        assert "Combined shadow" not in result.dataset.data_vars
    elif mode == "tower":
        assert "Rotor shadow" not in result.dataset.data_vars
        assert "Tower shadow" in result.dataset.data_vars
        assert "Combined shadow" not in result.dataset.data_vars
    elif mode == "both":
        assert "Rotor shadow" in result.dataset.data_vars
        assert "Tower shadow" in result.dataset.data_vars
        assert "Combined shadow" not in result.dataset.data_vars
    elif mode == "combined":
        assert "Rotor shadow" not in result.dataset.data_vars
        assert "Tower shadow" not in result.dataset.data_vars
        assert "Combined shadow" in result.dataset.data_vars


def test_run_grid_none(shadow_model):
    """Tests run with grid=None (should default to HorizontalGrid)."""
    result = shadow_model.run(grid=None, mode="both")
    assert isinstance(result, ShadowMap)
    assert result.dataset.attrs["result_type"] == "ShadowMap"
    assert "x" in result.dataset.coords
    assert "y" in result.dataset.coords


def test_run_grid_invalid_type(shadow_model):
    """Tests run with an invalid grid type."""
    with pytest.raises(NotImplementedError, match="must be instance of Grid or None"):
        shadow_model.run(grid="not a grid")


def test_call_method(shadow_model):
    """Tests the __call__ method directly."""
    rec_x_scalar = 12.01
    rec_y_scalar = 55.0
    rec_h_scalar = 0
    rotor_s, tower_s = shadow_model(
        rec_x_scalar,
        rec_y_scalar,
        rec_h_scalar,
        rec_crs="EPSG:4326",
        mode="both",
    )
    assert isinstance(rotor_s, np.ndarray)
    assert isinstance(tower_s, np.ndarray)
    assert rotor_s.shape == (len(SRC_X), 1, len(shadow_model.time))
    assert tower_s.shape == (len(SRC_X), 1, len(shadow_model.time))
    rotor_s_arr, tower_s_arr = shadow_model(
        POINTS_X, POINTS_Y, POINTS_H, rec_crs="EPSG:4326", mode="both"
    )
    assert rotor_s_arr.shape == (
        len(SRC_X),
        len(POINTS_X),
        len(shadow_model.time),
    )
    assert tower_s_arr.shape == (
        len(SRC_X),
        len(POINTS_X),
        len(shadow_model.time),
    )


def test_rotor_offset_functionality():
    """Test that rotor offset parameter works correctly"""
    time = pd.date_range("2024-01-01", "2024-01-02", freq="1h", tz="UTC")

    sm_default = ShadowModel(
        src_x=[12.0],
        src_y=[55.0],
        src_h=SRC_H,
        turbine_diameter=TURBINE_D,
        tower_diameter=TOWER_D,  # Default offset should be tower_diameter/2
        time=time,
        wind_direction=[0] * 25,
    )

    sm_custom = ShadowModel(
        src_x=[12.0],
        src_y=[55.0],
        src_h=SRC_H,
        turbine_diameter=TURBINE_D,
        tower_diameter=TOWER_D,
        time=time,
        wind_direction=[0] * 25,
        rotor_offset=15,  # 15 meter offset
    )

    # Check that rotor offsets are stored correctly
    assert sm_default.rotor_offset[0] == TOWER_D / 2
    assert sm_custom.rotor_offset[0] == 15.0

    # Source coordinates should be unchanged in __init__ (offset applied in shadow_tracing)
    np.testing.assert_array_equal(sm_default.src_x, [12.0])
    np.testing.assert_array_equal(sm_default.src_y, [55.0])
    np.testing.assert_array_equal(sm_custom.src_x, [12.0])
    np.testing.assert_array_equal(sm_custom.src_y, [55.0])

    # Test with east wind direction
    sm_east = ShadowModel(
        src_x=[12.0],
        src_y=[55.0],
        src_h=SRC_H,
        turbine_diameter=TURBINE_D,
        tower_diameter=TOWER_D,
        time=time,
        wind_direction=[90] * 25,  # East wind
        rotor_offset=10,
    )

    assert sm_east.rotor_offset[0] == 10.0

    # Test that shadow results work
    grid = XYGrid(
        x=np.linspace(11.99, 12.01, 3), y=np.linspace(54.99, 55.01, 3), h=0
    )
    result = sm_custom.run(grid=grid)
    assert result is not None


def test_memory_warning(default_time):
    """Tests that a warning is issued for potentially large result arrays."""
    n_turbines_large = 4
    n_receptors_large = 10000  # Larger size to trigger warning
    n_times_large = 50  # Larger size to trigger warning
    src_x_large = np.linspace(12.0, 12.1, n_turbines_large)
    src_y_large = np.linspace(55.0, 55.1, n_turbines_large)
    rec_x_large = np.linspace(11.9, 12.2, n_receptors_large)
    rec_y_large = np.linspace(54.9, 55.2, n_receptors_large)
    time_large = pd.date_range(
        "2024-01-01", periods=n_times_large, freq="1h", tz="UTC")
    wd_large = np.zeros(len(time_large))
    sm_large = ShadowModel(
        src_x=src_x_large,
        src_y=src_y_large,
        src_h=SRC_H,
        turbine_diameter=TURBINE_D,
        tower_diameter=TOWER_D,
        time=time_large,
        wind_direction=wd_large,
    )
    # GB - Very low threshold to trigger warning
    sm_large.memory_warning_limit = 0.001

    with patch("py_wake.shadow_models.shadow.solar_position") as mock_solar:
        dummy_sun = np.zeros((n_times_large, 3))
        dummy_sun[:, 2] = 0.1
        mock_solar.return_value = (dummy_sun, None)
        with pytest.warns(RuntimeWarning, match="Large shadow arrays detected!"):
            sm_large.shadow_tracing(
                rec_x_large,
                rec_y_large,
                np.zeros_like(rec_x_large),
                sm_large.turbine_dir_vector,
                dummy_sun,
                mode="both",
                time_batch_size=10,
                receptor_batch_size=2000,
                turbine_batch_size=2,
            )

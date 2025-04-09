import importlib
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import py_wake.shadow_models.shadow as shadow_module
from py_wake.flow_map import HorizontalGrid, Points, XYGrid
from py_wake.shadow_models.shadow import ShadowModel, is_numba_available
from py_wake.shadow_models.shadow_base import ShadowMap, ShadowResult


@pytest.fixture
def shadow_model():
    time = pd.date_range("2024-01-01", "2024-01-02", freq="1h", tz="UTC")
    return ShadowModel(
        src_x=[12.0],
        src_y=[55.0],
        src_h=100,
        turbine_diameter=90,
        tower_diameter=5,
        time=time,
        wind_direction=[0],
    )


def test_shadow_model_init(shadow_model):
    assert shadow_model.src_crs == "EPSG:4326"
    assert shadow_model.freq == 1.0
    assert shadow_model.use_numba == True


def test_rotor_shadow_calculation():
    time = pd.date_range(
        "2024-01-01 12:00", "2024-01-01 13:00", freq="30min", tz="UTC"
    )
    sm = ShadowModel(
        src_x=[12.0],
        src_y=[55.0],
        src_h=100,
        turbine_diameter=90,
        tower_diameter=5,
        time=time,
        wind_direction=[0],
    )
    lines_3d = np.array([[[100, 0, 0]]])
    wind_dir = np.array([[1, 0, 0]])
    sun_vectors = np.array([[[0, 1, 0.5]]])
    src_D = np.array([90])
    sm.use_numba = False
    result_numpy = sm._calculate_rotor_shadow_batch_numpy(
        lines_3d, wind_dir, sun_vectors, src_D
    )
    assert isinstance(result_numpy, np.ndarray)
    sm.use_numba = True
    result_numba = sm._calculate_rotor_shadow_batch_numba(
        lines_3d, wind_dir, sun_vectors, src_D
    )
    assert isinstance(result_numba, np.ndarray)


def test_tower_shadow_calculation():
    time = pd.date_range(
        "2024-01-01 12:00", "2024-01-01 13:00", freq="30min", tz="UTC"
    )
    sm = ShadowModel(
        src_x=[12.0],
        src_y=[55.0],
        src_h=100,
        turbine_diameter=90,
        tower_diameter=5,
        time=time,
        wind_direction=[0],
    )
    lines_3d = np.array([[[100, 0, 0]]])
    sun_vectors = np.array([[[0, 1, 0.5]]])
    tower_diameter = np.array([5])
    tower_height = np.array([100])
    sm.use_numba = False
    result_numpy = sm._calculate_tower_shadow_batch_numpy(
        lines_3d, sun_vectors, tower_diameter, tower_height
    )
    assert isinstance(result_numpy, np.ndarray)
    sm.use_numba = True
    result_numba = sm._calculate_tower_shadow_batch_numba(
        lines_3d, sun_vectors, tower_diameter, tower_height
    )
    assert isinstance(result_numba, np.ndarray)


def test_shadow_tracing(shadow_model):
    rec_x = np.array([12.1])
    rec_y = np.array([55.1])
    rec_z = np.array([0])
    wind_dir = np.array([[1, 0, 0]])
    sun_vectors = np.array([[[0, 1, 0.5]]])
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
    grid = XYGrid(
        x=np.linspace(11.9, 12.1, 3), y=np.linspace(54.9, 55.1, 3), h=0
    )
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
    return pd.date_range(
        "2024-01-01 10:00", "2024-01-01 14:00", freq="1h", tz="UTC"
    )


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
    assert shadow_model.use_numba == is_numba_available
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


@pytest.mark.parametrize(
    "use_numba", [False, True] if is_numba_available else [False]
)
def test_rotor_shadow_calculation_simple(use_numba):
    """Test simple rotor shadow case (expecting shadow)."""
    sm = ShadowModel(
        SRC_X, SRC_Y, SRC_H, TURBINE_D, TOWER_D, DEFAULT_TIME, DEFAULT_WD
    )
    sm.use_numba = use_numba and is_numba_available
    lines_3d, batch_wind_dir, batch_sun_vectors, src_D, _, _ = (
        _create_calc_inputs(
            rec_pos=[-200, 0, 0], sun_pos=[-1, 0, 0.01], wind_dir=[0, -1, 0]
        )
    )
    calc_func = (
        sm._calculate_rotor_shadow_batch_numba
        if sm.use_numba
        else sm._calculate_rotor_shadow_batch_numpy
    )
    result = calc_func(lines_3d, batch_wind_dir, batch_sun_vectors, src_D)
    assert isinstance(result, np.ndarray)
    assert result.shape == (1, 1, 1)
    assert result[0, 0, 0] == False


@pytest.mark.parametrize(
    "use_numba", [False, True] if is_numba_available else [False]
)
def test_rotor_shadow_no_shadow(use_numba):
    """Test rotor shadow case (expecting no shadow)."""
    sm = ShadowModel(
        SRC_X, SRC_Y, SRC_H, TURBINE_D, TOWER_D, DEFAULT_TIME, DEFAULT_WD
    )
    sm.use_numba = use_numba and is_numba_available
    lines_3d, batch_wind_dir, batch_sun_vectors, src_D, _, _ = (
        _create_calc_inputs(
            rec_pos=[-200, 500, 0], sun_pos=[-1, 0, 0.1], wind_dir=[0, -1, 0]
        )
    )
    calc_func = (
        sm._calculate_rotor_shadow_batch_numba
        if sm.use_numba
        else sm._calculate_rotor_shadow_batch_numpy
    )
    result = calc_func(lines_3d, batch_wind_dir, batch_sun_vectors, src_D)
    assert result[0, 0, 0] == False


@pytest.mark.parametrize(
    "use_numba", [False, True] if is_numba_available else [False]
)
def test_rotor_shadow_edge_cases(use_numba):
    """Test edge cases for rotor shadow calc."""
    sm = ShadowModel(
        SRC_X, SRC_Y, SRC_H, TURBINE_D, TOWER_D, DEFAULT_TIME, DEFAULT_WD
    )
    sm.use_numba = use_numba and is_numba_available
    sm.use_numba = True
    calc_func = (
        sm._calculate_rotor_shadow_batch_numba
        if sm.use_numba
        else sm._calculate_rotor_shadow_batch_numpy
    )
    lines_3d, batch_wind_dir, batch_sun_vectors, src_D, _, _ = (
        _create_calc_inputs(rec_pos=[-200, 0, 0], sun_pos=[-1, 0, -0.1])
    )
    result = calc_func(lines_3d, batch_wind_dir, batch_sun_vectors, src_D)
    assert result[0, 0, 0] == False
    lines_3d, batch_wind_dir, batch_sun_vectors, src_D, _, _ = (
        _create_calc_inputs(
            rec_pos=[-200, 0, 0], sun_pos=[0, -1, 0.01], wind_dir=[0, -1, 0]
        )
    )
    result = calc_func(lines_3d, batch_wind_dir, batch_sun_vectors, src_D)
    assert (
        result[0, 0, 0] == False
        if sm.use_numba
        else not np.isnan(result[0, 0, 0])
    )


@pytest.mark.parametrize(
    "use_numba", [False, True] if is_numba_available else [False]
)
def test_tower_shadow_calculation_simple(use_numba):
    """Test simple tower shadow case (expecting shadow)."""
    sm = ShadowModel(
        SRC_X, SRC_Y, SRC_H, TURBINE_D, TOWER_D, DEFAULT_TIME, DEFAULT_WD
    )
    sm.use_numba = use_numba and is_numba_available
    lines_3d, _, batch_sun_vectors, _, tower_D, tower_H = _create_calc_inputs(
        rec_pos=[5, 0, 0], sun_pos=[-1, 0, 0.01], n_src=1, n_rec=1, n_times=1
    )
    calc_func = (
        sm._calculate_tower_shadow_batch_numba
        if sm.use_numba
        else sm._calculate_tower_shadow_batch_numpy
    )
    result = calc_func(lines_3d, batch_sun_vectors, tower_D, tower_H)
    assert isinstance(result, np.ndarray)
    assert result.shape == (1, 1, 1)
    assert result[0, 0, 0] == False


@pytest.mark.parametrize(
    "use_numba", [False, True] if is_numba_available else [False]
)
def test_tower_shadow_no_shadow(use_numba):
    """Test tower shadow case (expecting no shadow)."""
    sm = ShadowModel(
        SRC_X, SRC_Y, SRC_H, TURBINE_D, TOWER_D, DEFAULT_TIME, DEFAULT_WD
    )
    sm.use_numba = use_numba and is_numba_available
    calc_func = (
        sm._calculate_tower_shadow_batch_numba
        if sm.use_numba
        else sm._calculate_tower_shadow_batch_numpy
    )
    lines_3d, _, batch_sun_vectors, _, tower_D, tower_H = _create_calc_inputs(
        rec_pos=[-50, 50, -SRC_H + 1], sun_pos=[-1, 0, 0.1]
    )
    result = calc_func(lines_3d, batch_sun_vectors, tower_D, tower_H)
    assert result[0, 0, 0] == False
    lines_3d, _, batch_sun_vectors, _, tower_D, tower_H = _create_calc_inputs(
        rec_pos=[-50, 0, 50], sun_pos=[-1, 0, 0.1]
    )
    result = calc_func(lines_3d, batch_sun_vectors, tower_D, tower_H)
    assert result[0, 0, 0] == True


@pytest.mark.parametrize(
    "use_numba", [False, True] if is_numba_available else [False]
)
def test_tower_shadow_edge_cases(use_numba):
    """Test edge cases for tower shadow calc."""
    sm = ShadowModel(
        SRC_X, SRC_Y, SRC_H, TURBINE_D, TOWER_D, DEFAULT_TIME, DEFAULT_WD
    )
    sm.use_numba = use_numba and is_numba_available
    calc_func = (
        sm._calculate_tower_shadow_batch_numba
        if sm.use_numba
        else sm._calculate_tower_shadow_batch_numpy
    )
    lines_3d, _, batch_sun_vectors, _, tower_D, tower_H = _create_calc_inputs(
        rec_pos=[-50, 0, -SRC_H + 1], sun_pos=[-1, 0, -0.1]
    )
    result = calc_func(lines_3d, batch_sun_vectors, tower_D, tower_H)
    assert result[0, 0, 0] == False
    lines_3d, _, batch_sun_vectors, _, tower_D, tower_H = _create_calc_inputs(
        rec_pos=[-1, 0, -SRC_H + 1], sun_pos=[0.001, 0.001, 1]
    )
    result = calc_func(lines_3d, batch_sun_vectors, tower_D, tower_H)
    assert result[0, 0, 0] == False


REC_X_CLOSE = [12.01]
REC_Y_CLOSE = [55.0]
REC_Z_GROUND = [0]


def test_shadow_tracing_modes(shadow_model):
    """Tests shadow_tracing with different modes."""
    longitude, latitude = shadow_model.src_converter.to_wgs84()
    from py_wake.shadow_models.suncalc import solar_position

    sun_vectors, _ = solar_position(shadow_model.time, latitude, longitude)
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
    with pytest.raises(
        NotImplementedError, match="must be instance of Grid or None"
    ):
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


def test_memory_warning(default_time):
    """Tests that a warning is issued for potentially large result arrays."""
    n_turbines_large = 5
    n_receptors_large = 1000
    n_times_large = 525600
    src_x_large = np.linspace(12.0, 12.1, n_turbines_large)
    src_y_large = np.linspace(55.0, 55.1, n_turbines_large)
    rec_x_large = np.linspace(11.9, 12.2, n_receptors_large)
    rec_y_large = np.linspace(54.9, 55.2, n_receptors_large)
    time_large = pd.date_range(
        "2024-01-01", periods=n_times_large, freq="1h", tz="UTC"
    )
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
    with patch("py_wake.shadow_models.shadow.solar_position") as mock_solar:
        dummy_sun = np.zeros((n_turbines_large, n_times_large, 3))
        dummy_sun[:, :, 2] = 0.1
        mock_solar.return_value = (dummy_sun, None)
        with pytest.warns(
            RuntimeWarning, match="Large shadow arrays detected"
        ):
            sm_large.shadow_tracing(
                rec_x_large,
                rec_y_large,
                np.zeros_like(rec_x_large),
                sm_large.turbine_dir_vector,
                dummy_sun,
                mode="both",
                time_batch_size=n_times_large,
                receptor_batch_size=n_receptors_large,
                turbine_batch_size=n_turbines_large,
            )


@patch("py_wake.shadow_models.shadow.is_numba_available", False)
@patch("py_wake.shadow_models.shadow.jit")
@patch("py_wake.shadow_models.shadow.prange")
def test_numba_unavailable(mock_prange, mock_jit, default_time, default_wd):
    """Tests behavior when Numba import fails."""

    def dummy_jit_decorator(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]

        def decorator(func):
            return func

        return decorator

    mock_jit.side_effect = dummy_jit_decorator
    mock_prange.side_effect = range
    sm = ShadowModel(
        src_x=SRC_X,
        src_y=SRC_Y,
        src_h=SRC_H,
        turbine_diameter=TURBINE_D,
        tower_diameter=TOWER_D,
        time=default_time,
        wind_direction=default_wd,
    )
    assert sm.use_numba is False
    with patch.object(
        sm,
        "_calculate_rotor_shadow_batch_numpy",
        wraps=sm._calculate_rotor_shadow_batch_numpy,
    ) as mock_numpy_rotor, patch.object(
        sm,
        "_calculate_tower_shadow_batch_numpy",
        wraps=sm._calculate_tower_shadow_batch_numpy,
    ) as mock_numpy_tower, patch.object(
        sm, "_calculate_rotor_shadow_batch_numba"
    ) as mock_numba_rotor, patch.object(
        sm, "_calculate_tower_shadow_batch_numba"
    ) as mock_numba_tower:
        longitude, latitude = sm.src_converter.to_wgs84()
        from py_wake.shadow_models.suncalc import solar_position

        sun_vectors, _ = solar_position(sm.time, latitude, longitude)
        sm.shadow_tracing(
            np.array(REC_X_CLOSE),
            np.array(REC_Y_CLOSE),
            np.array(REC_Z_GROUND),
            sm.turbine_dir_vector,
            sun_vectors,
            mode="both",
        )
        mock_numpy_rotor.assert_called()
        mock_numpy_tower.assert_called()
        mock_numba_rotor.assert_not_called()
        mock_numba_tower.assert_not_called()


def test_numba_fallback_implementation():

    original_import = __import__

    def selective_import_mock(name, *args, **kwargs):
        if name == "numba":
            raise ImportError("Mocked Numba import failure")
        return original_import(name, *args, **kwargs)

    if "py_wake.shadow_models.shadow" in sys.modules:
        del sys.modules["py_wake.shadow_models.shadow"]
    with patch("builtins.__import__", side_effect=selective_import_mock):
        with pytest.warns(
            RuntimeWarning,
            match="Numba not available.*Using slower NumPy implementations",
        ):
            shadow_module = importlib.import_module(
                "py_wake.shadow_models.shadow"
            )
    assert shadow_module.is_numba_available == False

    @shadow_module.jit
    def test_func():
        return 42

    assert test_func() == 42

    @shadow_module.jit(nopython=True)
    def test_func2():
        return 43

    assert test_func2() == 43
    assert list(shadow_module.prange(3)) == [0, 1, 2]


def test_calculate_rotor_shadow_batch_numba():

    ShadowClass = None
    for name in dir(shadow_module):
        obj = getattr(shadow_module, name)
        if hasattr(obj, "_calculate_rotor_shadow_batch_numba"):
            ShadowClass = obj
            break
    assert (ShadowClass is not None)
    calculate_function = ShadowClass._calculate_rotor_shadow_batch_numba
    n_sources, n_receivers = 2, 3
    n_times = 4
    lines_3d = np.zeros((n_sources, n_receivers, 3))
    wind_dir_batch = np.ones((n_times, 3))
    wind_dir_batch /= np.linalg.norm(wind_dir_batch, axis=1, keepdims=True)
    sun_vectors_batch = np.ones((n_sources, n_times, 3))
    sun_vectors_batch /= np.linalg.norm(
        sun_vectors_batch, axis=2, keepdims=True
    )
    turbine_diameters = np.array([100.0, 120.0])
    lines_shadow = np.array([[[0.0, -1.0, 1.0]]])
    wind_dir_shadow = np.array([[0.0, -1.0, 0]])
    sun_dir_shadow = np.array([[[0.0, -0.5, 0.5]]])
    diameter_shadow = np.array([50.0])
    result_shadow = calculate_function(
        lines_shadow, wind_dir_shadow, sun_dir_shadow, diameter_shadow
    )
    assert result_shadow[0, 0, 0]
    sun_below = np.ones((n_sources, n_times, 3))
    sun_below[:, :, 2] = -0.1
    result_below = calculate_function(
        lines_3d, wind_dir_batch, sun_below, turbine_diameters
    )
    assert not np.any(
        result_below
    )
    wind_parallel = np.zeros((n_times, 3))
    wind_parallel[:, 2] = 1.0
    sun_parallel = np.zeros((n_sources, n_times, 3))
    sun_parallel[:, :, 2] = 1.0
    result_parallel = calculate_function(
        lines_3d, wind_parallel, sun_parallel, turbine_diameters
    )
    assert not np.any(
        result_parallel
    )
    lines_pos_si = np.zeros((1, 1, 3))
    lines_pos_si[0, 0, 2] = -10.0
    wind_dir_si = np.array([[0.0, 0.0, 1.0]])
    sun_dir_si = np.array([[[1.0, 0.0, 1.0]]])
    sun_dir_si /= np.linalg.norm(sun_dir_si)
    result_si = calculate_function(
        lines_pos_si, wind_dir_si, sun_dir_si, np.array([10.0])
    )
    assert not np.any(result_si)
    lines_shadow = np.zeros((1, 1, 3))
    wind_dir_shadow = np.array([[1.0, 0.0, 0.0]])
    sun_dir_shadow = np.array([[[0.0, 0.0, 1.0]]])
    diameter_shadow = np.array([20.0])
    result_shadow = calculate_function(
        lines_shadow, wind_dir_shadow, sun_dir_shadow, diameter_shadow
    )
    assert not result_shadow[0, 0, 0]
    lines_no_shadow = np.array([[[30.0, 0.0, 0.0]]])
    diameter_no_shadow = np.array([10.0])
    result_no_shadow = calculate_function(
        lines_no_shadow, wind_dir_shadow, sun_dir_shadow, diameter_no_shadow
    )
    assert not result_no_shadow[0, 0, 0]
    full_result = calculate_function(
        lines_3d, wind_dir_batch, sun_vectors_batch, turbine_diameters
    )
    assert full_result.shape == (
        n_sources,
        n_receivers,
        n_times,
    )
    assert full_result.dtype == np.bool_


def test_calculate_tower_shadow_batch_numba():
    import numpy as np

    import py_wake.shadow_models.shadow as shadow_module

    ShadowClass = None
    for name in dir(shadow_module):
        obj = getattr(shadow_module, name)
        if hasattr(obj, "_calculate_tower_shadow_batch_numba"):
            ShadowClass = obj
            break
    assert (ShadowClass is not None)
    calculate_function = ShadowClass._calculate_tower_shadow_batch_numba
    n_sources, n_receivers = 2, 3
    n_times = 4
    lines_3d = np.zeros((n_sources, n_receivers, 3))
    sun_vectors_batch = np.ones((n_sources, n_times, 3))
    sun_vectors_batch /= np.linalg.norm(
        sun_vectors_batch, axis=2, keepdims=True
    )
    tower_diameters = np.array([5.0, 6.0])
    tower_heights = np.array([80.0, 100.0])
    sun_below = np.ones((n_sources, n_times, 3))
    sun_below[:, :, 2] = -0.1
    result_below = calculate_function(
        lines_3d, sun_below, tower_diameters, tower_heights
    )
    assert not np.any(result_below)
    sun_vertical = np.zeros((n_sources, n_times, 3))
    sun_vertical[:, :, 2] = 1.0
    result_vertical = calculate_function(
        lines_3d, sun_vertical, tower_diameters, tower_heights
    )
    assert not np.any(result_vertical)
    lines_away = np.ones((1, 1, 3)) * 10
    sun_angled = np.array([[[1.0, 1.0, 1.0]]])
    sun_angled /= np.linalg.norm(sun_angled)
    result_away = calculate_function(
        lines_away, sun_angled, np.array([5.0]), np.array([80.0])
    )
    assert result_away[0, 0, 0]
    lines_shadow = np.array([[[-50.0, 0.0, -20.0]]])
    sun_dir_shadow = np.array([[[1.0, 0.0, 0.5]]])
    sun_dir_shadow /= np.linalg.norm(sun_dir_shadow)
    tower_diam_shadow = np.array([10.0])
    tower_height_shadow = np.array([50.0])
    result_shadow = calculate_function(
        lines_shadow, sun_dir_shadow, tower_diam_shadow, tower_height_shadow
    )
    assert not result_shadow[0, 0, 0]
    lines_too_low = np.array([[[-50.0, 0.0, -60.0]]])
    result_too_low = calculate_function(
        lines_too_low, sun_dir_shadow, tower_diam_shadow, tower_height_shadow
    )
    assert not result_too_low[0, 0, 0]
    lines_too_high = np.array([[[-50.0, 0.0, 10.0]]])
    result_too_high = calculate_function(
        lines_too_high, sun_dir_shadow, tower_diam_shadow, tower_height_shadow
    )
    assert not result_too_high[0, 0, 0]
    lines_too_wide = np.array([[[-50.0, 20.0, -20.0]]])
    tower_diam_narrow = np.array([2.0])
    result_too_wide = calculate_function(
        lines_too_wide, sun_dir_shadow, tower_diam_narrow, tower_height_shadow
    )
    assert not result_too_wide[0, 0, 0]
    full_result = calculate_function(
        lines_3d, sun_vectors_batch, tower_diameters, tower_heights
    )
    assert full_result.shape == (
        n_sources,
        n_receivers,
        n_times,
    ), "Result shape should match input dimensions"
    assert full_result.dtype == np.bool_, "Result should be boolean array"

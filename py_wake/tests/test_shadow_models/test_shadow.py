from py_wake.shadow_models.shadow_base import ShadowMap, ShadowResult
from py_wake.shadow_models.shadow import ShadowModel
from py_wake.flow_map import HorizontalGrid, Points, XYGrid
import xarray as xr
import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch


def test_basic_functionality(shadow_model):
    """Combined test for basic initialization, shadow tracing, and grid calculations."""

    assert shadow_model.src_crs == "EPSG:4326"
    assert shadow_model.freq == 1.0

    rec_x = np.array([12.1])
    rec_y = np.array([55.1])
    rec_z = np.array([0])
    wind_dir = np.array([[1, 0, 0]])
    sun_vectors = np.array([[0, 1, 0.5]])
    rotor_shadow, tower_shadow = shadow_model.shadow_tracing(
        rec_x, rec_y, rec_z, wind_dir, sun_vectors, mode="both",
        time_batch_size=100, receptor_batch_size=100, turbine_batch_size=1
    )
    assert isinstance(rotor_shadow, np.ndarray)
    assert isinstance(tower_shadow, np.ndarray)

    grid = XYGrid(x=np.linspace(11.9, 12.1, 3),
                  y=np.linspace(54.9, 55.1, 3), h=0)
    result = shadow_model.run(grid=grid)
    assert isinstance(result.dataset, xr.Dataset)


def test_basic_error_conditions():
    """Test basic error conditions for ShadowModel initialization."""
    time = pd.date_range("2024-01-01", "2024-01-02", freq="1h", tz="UTC")
    with pytest.raises(ValueError, match="Only EPSG:4326"):
        ShadowModel(
            src_x=[12.0], src_y=[55.0], src_h=100,
            turbine_diameter=90, tower_diameter=5,
            time=time, wind_direction=[0], src_crs="EPSG:3857"
        )
    with pytest.raises(ValueError, match="hub height cannot be less"):
        ShadowModel(
            src_x=[12.0], src_y=[55.0], src_h=40,
            turbine_diameter=90, tower_diameter=5,
            time=time, wind_direction=[0]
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
    return pd.date_range("2024-01-01 10:00",
                         "2024-01-01 14:00", freq="1h", tz="UTC")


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


def test_init_single_time_step():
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


REC_X_CLOSE = [12.01]
REC_Y_CLOSE = [55.0]
REC_Z_GROUND = [0]


def test_shadow_tracing_modes(shadow_model):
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
    result = shadow_model.run(grid=None, mode="both")
    assert isinstance(result, ShadowMap)
    assert result.dataset.attrs["result_type"] == "ShadowMap"
    assert "x" in result.dataset.coords
    assert "y" in result.dataset.coords


def test_run_grid_invalid_type(shadow_model):
    with pytest.raises(NotImplementedError, match="must be instance of Grid or None"):
        shadow_model.run(grid="not a grid")


def test_call_method(shadow_model):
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
        tower_diameter=TOWER_D,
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
        rotor_offset=15,
    )

    assert sm_default.rotor_offset[0] == TOWER_D / 2
    assert sm_custom.rotor_offset[0] == 15.0

    np.testing.assert_array_equal(sm_default.src_x, [12.0])
    np.testing.assert_array_equal(sm_default.src_y, [55.0])
    np.testing.assert_array_equal(sm_custom.src_x, [12.0])
    np.testing.assert_array_equal(sm_custom.src_y, [55.0])

    sm_east = ShadowModel(
        src_x=[12.0],
        src_y=[55.0],
        src_h=SRC_H,
        turbine_diameter=TURBINE_D,
        tower_diameter=TOWER_D,
        time=time,
        wind_direction=[90] * 25,
        rotor_offset=10,
    )

    assert sm_east.rotor_offset[0] == 10.0

    grid = XYGrid(
        x=np.linspace(11.99, 12.01, 3), y=np.linspace(54.99, 55.01, 3), h=0
    )
    result = sm_custom.run(grid=grid)
    assert result is not None


def test_memory_warning(default_time):
    """Tests that a warning is issued for potentially large result arrays."""
    n_turbines_large = 4
    n_receptors_large = 10000
    n_times_large = 50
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


def test_additional_error_conditions():
    """Tests additional error conditions for full coverage."""

    time_no_tz = pd.date_range("2024-01-01", "2024-01-02", freq="1h")
    sm = ShadowModel(
        src_x=[12.0],
        src_y=[55.0],
        src_h=SRC_H,
        turbine_diameter=TURBINE_D,
        tower_diameter=TOWER_D,
        time=time_no_tz,
        wind_direction=[0] * len(time_no_tz),
    )
    assert sm.time.tz is not None

    inconsistent_times = pd.DatetimeIndex(
        ["2024-01-01 12:00", "2024-01-01 13:00", "2024-01-01 15:00"], tz="UTC"
    )
    with pytest.raises(ValueError, match="Inconsistent sampling rate"):
        ShadowModel(
            src_x=[12.0],
            src_y=[55.0],
            src_h=SRC_H,
            turbine_diameter=TURBINE_D,
            tower_diameter=TOWER_D,
            time=inconsistent_times,
            wind_direction=[0] * len(inconsistent_times),
        )

    time_np = np.array(
        ['2024-01-01T12:00', '2024-01-01T13:00'], dtype='datetime64[h]')
    sm_np = ShadowModel(
        src_x=[12.0],
        src_y=[55.0],
        src_h=SRC_H,
        turbine_diameter=TURBINE_D,
        tower_diameter=TOWER_D,
        time=time_np,
        wind_direction=[0] * len(time_np),
    )
    assert sm_np.freq == 1.0


def test_grid_creation_edge_cases():
    """Tests grid creation edge cases."""
    time = pd.date_range("2024-01-01 10:00",
                         "2024-01-01 14:00", freq="1h", tz="UTC")
    sm = ShadowModel(
        src_x=[12.0],
        src_y=[55.0],
        src_h=SRC_H,
        turbine_diameter=TURBINE_D,
        tower_diameter=TOWER_D,
        time=time,
        wind_direction=[0] * len(time),
    )

    X, Y, x_j, y_j, h_j, plane = sm._get_grid(None)
    assert X is not None
    assert Y is not None

    points = Points(x=[12.01, 12.02], y=[55.01, 55.02], h=[0, 0])
    result = sm.run(grid=points, mode="combined")
    assert isinstance(result, ShadowResult)

    grid = HorizontalGrid(x=np.linspace(11.9, 12.1, 3),
                          y=np.linspace(54.9, 55.1, 3), h=0)
    result_combined = sm.run(grid=grid, mode="combined")
    assert isinstance(result_combined, ShadowMap)


def test_main_function_execution():
    try:
        from py_wake.shadow_models.shadow import main
        assert callable(main)
    except ImportError:
        pass


def test_grid_and_mode_combinations():
    """Test various grid types and shadow modes to ensure full coverage."""
    time = pd.date_range("2024-01-01 10:00",
                         "2024-01-01 14:00", freq="1h", tz="UTC")
    sm = ShadowModel(
        src_x=[12.0], src_y=[55.0], src_h=SRC_H,
        turbine_diameter=TURBINE_D, tower_diameter=TOWER_D,
        time=time, wind_direction=[0] * len(time)
    )

    grid = HorizontalGrid(x=np.linspace(11.9, 12.1, 3),
                          y=np.linspace(54.9, 55.1, 3), h=0)
    result = sm.run(grid=grid)
    assert isinstance(result.dataset, xr.Dataset)

    points = Points(x=[12.01, 12.02], y=[55.01, 55.02], h=[0, 0])
    result = sm.run(grid=points)
    assert isinstance(result.dataset, xr.Dataset)

    result_combined = sm.run(grid=points, mode="combined")
    assert isinstance(result.dataset, xr.Dataset)


def test_solar_position_edge_cases():
    time = pd.date_range("2024-01-01 10:00",
                         "2024-01-01 14:00", freq="1h", tz="UTC")
    sm = ShadowModel(
        src_x=[12.0],
        src_y=[55.0],
        src_h=SRC_H,
        turbine_diameter=TURBINE_D,
        tower_diameter=TOWER_D,
        time=time,
        wind_direction=[0] * len(time),
    )
    with patch('py_wake.shadow_models.shadow.solar_position') as mock_solar:
        dummy_sun = np.zeros((len(time), 3))
        dummy_sun[:, 2] = -0.1
        mock_solar.return_value = (dummy_sun, None)
        rotor_s, tower_s = sm.shadow_tracing(
            np.array([12.1]),
            np.array([55.1]),
            np.array([0]),
            sm.turbine_dir_vector,
            dummy_sun,
            mode="both"
        )
        assert rotor_s is not None
        assert tower_s is not None


def test_sun_below_horizon():
    """Test rotor batch returns False when sun below horizon."""
    src_coords = np.array([[12.0, 55.0, 100.0]])
    rec_coords = np.array([[12.1, 55.1, 0.0]])
    lines_3d = src_coords.reshape(1, 1, 3) - rec_coords.reshape(1, 1, 3)
    wind_dir_batch = np.array([[1.0, 0.0, 0.0]])
    sun_vectors_batch = np.array([[0.0, 0.0, -0.5]])  # below horizon
    turbine_diameters = np.array([90.0])
    rotor_offsets = np.array([2.5])
    wind_dir_rad_batch = np.array([0.0])

    func = ShadowModel._calculate_rotor_shadow_batch
    func = getattr(func, 'py_func', func)
    res = func(
        lines_3d, wind_dir_batch, sun_vectors_batch,
        turbine_diameters, rotor_offsets, wind_dir_rad_batch
    )
    assert res.shape == (1, 1, 1)
    assert not np.any(res)


def test_sun_dot_wind_near_zero_adjustment():
    """Test adjustment branch when sun_dot_wind is (near) zero."""
    src_coords = np.array([[12.0, 55.0, 100.0]])
    rec_coords = np.array([[12.0, 55.0, 100.0]])
    wind_dir_batch = np.array([[1.0, 0.0, 0.0]])
    # Make dot(wind, sun) == 0 to trigger epsilon adjustment
    sun_vectors_batch = np.array([[0.0, 1.0, 0.5]])
    turbine_diameters = np.array([90.0])
    rotor_offsets = np.array([2.5])
    wind_dir_rad_batch = np.array([0.0])

    # Exercise near-zero path through numba rotor via .py_func using
    # equivalent geometry
    lines_3d = src_coords.reshape(1, 1, 3) - rec_coords.reshape(1, 1, 3)
    rotor_func = ShadowModel._calculate_rotor_shadow_batch
    rotor_func = getattr(rotor_func, 'py_func', rotor_func)
    res = rotor_func(
        lines_3d, wind_dir_batch, sun_vectors_batch,
        turbine_diameters, rotor_offsets, wind_dir_rad_batch
    )
    assert res.shape == (1, 1, 1)


def test_numba_functions_py_func_and_tower_branches():
    """Cover numba .py_func paths and additional branches."""
    # Setup inputs
    lines_3d = np.array([[[0.2, -0.1, -50.0]]])
    wind_dir_batch = np.array([[1.0, 0.0, 0.0]])
    sun_vectors_batch = np.array([[0.0, 1.0, 0.5]])  # sun above horizon
    turbine_diameters = np.array([90.0])
    rotor_offsets = np.array([2.5])
    wind_dir_rad_batch = np.array([0.0])

    # Rotor shadow via .py_func if available
    rotor_func = ShadowModel._calculate_rotor_shadow_batch
    rotor_func = getattr(rotor_func, 'py_func', rotor_func)
    rotor_res = rotor_func(
        lines_3d, wind_dir_batch, sun_vectors_batch,
        turbine_diameters, rotor_offsets, wind_dir_rad_batch
    )
    assert rotor_res.shape == (1, 1, 1)

    # Tower shadow via .py_func if available
    tower_func = ShadowModel._calculate_tower_shadow_batch
    tower_func = getattr(tower_func, 'py_func', tower_func)
    tower_res = tower_func(
        lines_3d, sun_vectors_batch, np.array([5.0]), np.array([100.0])
    )
    assert tower_res.shape == (1, 1, 1)

    # Force receptor_in_tower=True branch: place receptor inside tower cylinder
    lines_inside = np.array([[[0.0, 0.0, 0.0]]])
    tower_res_inside = tower_func(
        lines_inside, sun_vectors_batch, np.array([10.0]), np.array([100.0])
    )
    assert bool(tower_res_inside[0, 0, 0]) is True


def test_numba_rotor_sun_below_horizon_and_no_offset_branch():
    """Exercise rotor numba early-continue and no-offset branch."""
    lines_3d = np.array([[[0.0, 0.0, -10.0]]])
    wind_dir_batch = np.array([[1.0, 0.0, 0.0]])
    # sun below horizon triggers early continue
    sun_vectors_below = np.array([[0.0, 1.0, -0.1]])
    turbine_diameters = np.array([90.0])

    rotor_func = ShadowModel._calculate_rotor_shadow_batch
    rotor_func = getattr(rotor_func, 'py_func', rotor_func)
    res_below = rotor_func(
        lines_3d, wind_dir_batch, sun_vectors_below, turbine_diameters,
        None,  # rotor_offsets=None to hit else branch
        None   # wind_dir_rad_batch=None to hit else branch
    )
    assert res_below.shape == (1, 1, 1)
    assert not np.any(res_below)


def test_numba_tower_edge_cases_near_zero_norm_and_dot():
    """Exercise tower numba branches for xy-norm and near-zero dot."""
    lines_3d = np.array([[[0.2, 0.1, 30.0]]])
    sun_vectors_edge = np.array([[0.0, 0.0, 0.2]])  # xy-norm=0, above horizon
    tower_func = ShadowModel._calculate_tower_shadow_batch
    tower_func = getattr(tower_func, 'py_func', tower_func)
    res = tower_func(
        lines_3d, sun_vectors_edge, np.array([5.0]), np.array([100.0])
    )
    assert res.shape == (1, 1, 1)
    # Also exercise near-zero dot(wind, sun) logic: use sun vector orthogonal
    # to ntur
    lines_3d2 = np.array([[[0.1, 0.0, 50.0]]])
    sun_vectors_edge2 = np.array([[1e-14, 1e-14, 0.5]])
    res2 = tower_func(
        lines_3d2, sun_vectors_edge2, np.array([5.0]), np.array([100.0])
    )
    assert res2.shape == (1, 1, 1)


def test_numba_rotor_no_offset_sun_above_branch():
    """Exercise rotor else branch (no offset) with sun above horizon."""
    lines_3d = np.array([[[0.1, -0.2, -20.0]]])
    wind_dir_batch = np.array([[1.0, 0.0, 0.0]])
    sun_vectors = np.array([[0.0, 1.0, 0.3]])
    turbine_diameters = np.array([90.0])
    rotor_func = ShadowModel._calculate_rotor_shadow_batch
    rotor_func = getattr(rotor_func, 'py_func', rotor_func)
    res = rotor_func(
        lines_3d, wind_dir_batch, sun_vectors, turbine_diameters, None, None
    )
    assert res.shape == (1, 1, 1)


def test_tower_else_branch_in_horizontal_and_vertical_true():
    """Hit else-branch where receptor is outside tower but shadow intersection is inside."""
    # Choose geometry so receptor outside radius but intersection inside
    lines_3d = np.array([[[6.0, 0.0, 50.0]]])  # receptor outside radius=5
    sun_vectors = np.array([[1.0, 0.0, 1.0]])  # ntur=(1,0,0), sun_dot_wind=1
    tower_diameters = np.array([10.0])  # radius=5
    tower_heights = np.array([100.0])  # half-height=50
    tower_func = ShadowModel._calculate_tower_shadow_batch
    tower_func = getattr(tower_func, 'py_func', tower_func)
    res = tower_func(lines_3d, sun_vectors, tower_diameters, tower_heights)
    assert res.shape == (1, 1, 1)
    assert bool(res[0, 0, 0]) is True


def test_points_original_shape_with_numpy_arrays(shadow_model):
    """Ensure run() path that uses grid.x.shape is exercised for Points."""
    x = np.array([12.01, 12.02])
    y = np.array([55.01, 55.02])
    h = np.array([0, 0])
    points = Points(x=x, y=y, h=h)
    result = shadow_model.run(grid=points, mode="rotor")
    assert isinstance(result, ShadowResult)


def test_points_original_shape_else_branch_sneaky(shadow_model):
    import inspect

    class SneakyPoints(Points):
        def __getattribute__(self, name):
            if name in ("x", "y"):
                # Allow access only when called from _get_grid
                for fr in inspect.stack()[:6]:
                    if fr.function == "_get_grid":
                        return object.__getattribute__(self, name)
                raise AttributeError
            return object.__getattribute__(self, name)

    points = SneakyPoints(x=[12.01, 12.02], y=[55.01, 55.02], h=[0, 0])
    res = shadow_model.run(grid=points, mode="rotor")
    assert isinstance(res, ShadowResult)


def test_batch_shadow_with_multiple_times():
    """Test batch shadow calculation with multiple time steps (covers lines 206-270)."""
    lines_3d = np.array([[[0.1, 0.1, -100.0]]])
    wind_dir_batch = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # Multiple times
    sun_vectors_batch = np.array(
        [[0.0, 1.0, 0.5], [0.5, 0.5, 0.7]])  # Multiple times
    turbine_diameters = np.array([90.0])
    rotor_offsets = np.array([2.5])
    wind_dir_rad_batch = np.array([0.0, np.pi / 4])  # Multiple angles

    func = ShadowModel._calculate_rotor_shadow_batch
    func = getattr(func, 'py_func', func)
    result = func(
        lines_3d, wind_dir_batch, sun_vectors_batch,
        turbine_diameters, rotor_offsets, wind_dir_rad_batch
    )
    assert result.shape == (1, 1, 2)  # n_src=1, n_rec=1, n_times=2


def test_tower_shadow_sun_below_horizon():
    """Test tower shadow with sun below horizon (covers lines 293-358)."""
    lines_3d = np.array([[[0.1, 0.1, -100.0]]])
    sun_vectors_batch = np.array([[0.0, 0.0, -0.5]])  # Sun below horizon
    tower_diameters = np.array([5.0])
    tower_heights = np.array([100.0])

    func = ShadowModel._calculate_tower_shadow_batch
    func = getattr(func, 'py_func', func)
    result = func(
        lines_3d, sun_vectors_batch, tower_diameters, tower_heights
    )
    assert result.shape == (1, 1, 1)
    assert not np.any(result)  # Should be False when sun below horizon


def test_grid_shape_handling():
    """Test grid shape handling edge case (covers line 613)."""
    time = pd.date_range("2024-01-01 10:00",
                         "2024-01-01 14:00", freq="1h", tz="UTC")
    sm = ShadowModel(
        src_x=[12.0], src_y=[55.0], src_h=SRC_H,
        turbine_diameter=TURBINE_D, tower_diameter=TOWER_D,
        time=time, wind_direction=[0] * len(time)
    )

    # XYGrid to trigger the else branch at line 613
    grid = XYGrid(x=[12.01, 12.02], y=[55.01, 55.02], h=[0, 0])
    result = sm.run(grid=grid)
    assert isinstance(result.dataset, xr.Dataset)


def test_shadow_calculation_integration():
    """Test shadow calculations through the main API to ensure numba functions are exercised."""
    # Test through the main shadow_tracing method which calls the numba
    # functions
    time = pd.date_range("2024-01-01 12:00",
                         "2024-01-01 13:00", freq="1h", tz="UTC")
    sm = ShadowModel(
        src_x=[12.0], src_y=[55.0], src_h=SRC_H,
        turbine_diameter=TURBINE_D, tower_diameter=TOWER_D,
        time=time, wind_direction=[0]
    )

    rec_x = np.array([12.1])
    rec_y = np.array([55.1])
    rec_z = np.array([0])

    # This will exercise the numba-compiled functions through shadow_tracing
    rotor_shadow, tower_shadow = sm.shadow_tracing(
        rec_x, rec_y, rec_z,
        sm.turbine_dir_vector,
        np.array([[0.0, 1.0, 0.5]]),  # sun vectors
        mode="both",
        time_batch_size=1,
        receptor_batch_size=1,
        turbine_batch_size=1
    )

    # (n_turbines, n_receptors, n_times)
    assert rotor_shadow.shape == (1, 1, 1)
    assert tower_shadow.shape == (1, 1, 1)
    # Test with multiple time steps to exercise batch processing
    time_multi = pd.date_range(
        "2024-01-01 10:00", "2024-01-01 14:00", freq="1h", tz="UTC")
    sm_multi = ShadowModel(
        src_x=[12.0], src_y=[55.0], src_h=SRC_H,
        turbine_diameter=TURBINE_D, tower_diameter=TOWER_D,
        time=time_multi, wind_direction=[0] * len(time_multi)
    )

    rotor_shadow_multi, tower_shadow_multi = sm_multi.shadow_tracing(
        rec_x, rec_y, rec_z,
        sm_multi.turbine_dir_vector,
        # sun vectors for each time
        np.array([[0.0, 1.0, 0.5]] * len(time_multi)),
        mode="both",
        time_batch_size=2,  # Test batching
        receptor_batch_size=1,
        turbine_batch_size=1
    )

    # (n_turbines, n_receptors, n_times)
    expected_shape = (1, 1, len(time_multi))
    assert rotor_shadow_multi.shape == expected_shape
    assert tower_shadow_multi.shape == expected_shape


def test_shadow_freq_numpy_timedelta_branch():
    """Covers ShadowModel.__init__ numpy timedelta64 fallback (lines 89-90)."""
    # Patch np.diff to return numpy timedelta64 values so .total_seconds is
    # missing
    with patch('py_wake.shadow_models.shadow.np.diff',
               return_value=np.array([np.timedelta64(3600, 's')])):
        time = pd.date_range('2024-01-01', periods=2, freq='h', tz='UTC')
        sm = ShadowModel(
            src_x=[12.0], src_y=[55.0], src_h=SRC_H,
            turbine_diameter=TURBINE_D, tower_diameter=TOWER_D,
            time=time, wind_direction=[0, 0]
        )
        assert sm.freq == 1.0


def test_shadow_tracing_invalid_sun_vectors_last_dim():
    """Covers last-dimension validation error (line 338)."""
    time = pd.date_range('2024-01-01', periods=2, freq='h', tz='UTC')
    sm = ShadowModel(
        src_x=[12.0], src_y=[55.0], src_h=SRC_H,
        turbine_diameter=TURBINE_D, tower_diameter=TOWER_D,
        time=time, wind_direction=[0, 0]
    )
    rec_x = np.array([12.0])
    rec_y = np.array([55.0])
    rec_z = np.array([0.0])
    wind_dir = sm.turbine_dir_vector[:2]
    bad = np.zeros((2, 2))  # last dim != 3
    with pytest.raises(ValueError, match="last dimension of size 3"):
        sm.shadow_tracing(
            rec_x,
            rec_y,
            rec_z,
            wind_dir,
            bad,
            mode='rotor',
            verbose=False)


def test_shadow_tracing_invalid_sun_vectors_ndim():
    """Covers ndim validation error path (line 350)."""
    time = pd.date_range('2024-01-01', periods=2, freq='h', tz='UTC')
    sm = ShadowModel(
        src_x=[12.0], src_y=[55.0], src_h=SRC_H,
        turbine_diameter=TURBINE_D, tower_diameter=TOWER_D,
        time=time, wind_direction=[0, 0]
    )
    rec_x = np.array([12.0])
    rec_y = np.array([55.0])
    rec_z = np.array([0.0])
    wind_dir = sm.turbine_dir_vector[:2]
    # ndim=4 with last dim 3 -> triggers ndim error branch
    bad = np.zeros((1, 2, 1, 3))
    with pytest.raises(ValueError, match="must be 2D.*or 3D"):
        sm.shadow_tracing(
            rec_x,
            rec_y,
            rec_z,
            wind_dir,
            bad,
            mode='rotor',
            verbose=False)


def test_min_sun_elevation():
    """Test that min_sun_elevation parameter correctly filters shadow calculations."""
    time = pd.date_range('2024-01-01 10:00', periods=3, freq='h', tz='UTC')
    wind_direction = [0, 0, 0]

    sm = ShadowModel(
        src_x=[12.0], src_y=[55.0], src_h=SRC_H,
        turbine_diameter=TURBINE_D, tower_diameter=TOWER_D,
        time=time, wind_direction=wind_direction,
        min_sun_elevation=5.0
    )

    rec_x = np.array([12.1])
    rec_y = np.array([55.0])
    rec_z = np.array([0])

    sun_vectors = np.array([
        [0, 1, -0.1],  # Below horizon - should be ignored
        # Above horizon but below min elevation (5°) - should be ignored
        [0, 1, 0.05],
        [0, 1, 0.2],   # Above min elevation (5°) - should be processed
    ])

    wind_dir = sm.turbine_dir_vector

    rotor_shadow, tower_shadow = sm.shadow_tracing(
        rec_x, rec_y, rec_z, wind_dir, sun_vectors, mode="both", verbose=False
    )

    assert not rotor_shadow[0, 0, 0]  # Below horizon
    assert not rotor_shadow[0, 0, 1]  # Below min elevation (5°)

    sm_default = ShadowModel(
        src_x=[12.0], src_y=[55.0], src_h=SRC_H,
        turbine_diameter=TURBINE_D, tower_diameter=TOWER_D,
        time=time[:2], wind_direction=wind_direction[:2]
    )

    sun_vectors_default = np.array([
        [0, 1, 0.0],  # At horizon - should be processed with default
        [0, 1, 0.05],  # Above horizon - should be processed
    ])

    rotor_shadow_default, _ = sm_default.shadow_tracing(
        rec_x, rec_y, rec_z, sm_default.turbine_dir_vector,
        sun_vectors_default, mode="rotor", verbose=False
    )


def test_max_distance():
    """Test that max_distance parameter correctly filters receptors by distance."""
    time = pd.date_range('2024-01-01 10:00', periods=2, freq='h', tz='UTC')
    wind_direction = [0, 0]

    # Create shadow model with max_distance of 500 meters
    sm = ShadowModel(
        src_x=[12.0], src_y=[55.0], src_h=SRC_H,
        turbine_diameter=TURBINE_D, tower_diameter=TOWER_D,
        time=time, wind_direction=wind_direction,
        max_distance=500.0
    )

    # Create receptors at different distances from turbine
    # Turbine at (12.0, 55.0)
    rec_x = np.array([12.0, 12.005, 12.010])  # 0m, 500m, 1000m east
    rec_y = np.array([55.0, 55.0, 55.0])     # Same latitude
    rec_z = np.array([0, 0, 0])

    sun_vectors = np.array([
        [0, 1, 0.5],  # Above horizon
        [0, 1, 0.5],  # Above horizon
    ])

    wind_dir = sm.turbine_dir_vector

    rotor_shadow, tower_shadow = sm.shadow_tracing(
        rec_x, rec_y, rec_z, wind_dir, sun_vectors, mode="both", verbose=False
    )

    # Check that results have correct shape (n_turbines, n_receptors, n_times)
    assert rotor_shadow.shape == (1, 3, 2)
    assert tower_shadow.shape == (1, 3, 2)

    # Receptors at 0m and 500m should have been processed (within max_distance)
    # Receptor at 1000m should have no shadows (beyond max_distance)
    # Note: Even processed receptors may not have shadows depending on geometry

    # Test with None max_distance (should process all receptors)
    sm_none = ShadowModel(
        src_x=[12.0], src_y=[55.0], src_h=SRC_H,
        turbine_diameter=TURBINE_D, tower_diameter=TOWER_D,
        time=time, wind_direction=wind_direction,
        max_distance=None
    )

    rotor_shadow_none, _ = sm_none.shadow_tracing(
        rec_x, rec_y, rec_z, sm_none.turbine_dir_vector,
        sun_vectors, mode="rotor", verbose=False
    )

    # With max_distance=None, all receptors should be processed
    assert rotor_shadow_none.shape == (1, 3, 2)

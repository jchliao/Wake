import numpy as np
import pandas as pd
import pytest
import xarray as xr
from py_wake.flow_map import Points, XYGrid
from py_wake.shadow_models.shadow import ShadowModel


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
        wind_direction=[0]
    )


def test_shadow_model_init(shadow_model):
    assert shadow_model.src_crs == "EPSG:4326"
    assert shadow_model.freq == 1.0
    # assert shadow_model.use_numba == True


def test_rotor_shadow_calculation():
    time = pd.date_range("2024-01-01 12:00",
                         "2024-01-01 13:00", freq="30min", tz="UTC")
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

    # Test NumPy implementation
    # sm.use_numba = False
    # result_numpy = sm._calculate_rotor_shadow_batch_numpy(
    #     lines_3d, wind_dir, sun_vectors, src_D)
    # assert isinstance(result_numpy, np.ndarray)

    # Test Numba implementation
    # sm.use_numba = True
    result_numba = sm._calculate_rotor_shadow_batch_numba(
        lines_3d, wind_dir, sun_vectors, src_D)
    assert isinstance(result_numba, np.ndarray)


def test_tower_shadow_calculation():
    time = pd.date_range("2024-01-01 12:00",
                         "2024-01-01 13:00", freq="30min", tz="UTC")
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

    # Test NumPy implementation
    # sm.use_numba = False
    # result_numpy = sm._calculate_tower_shadow_batch_numpy(
    #     lines_3d, sun_vectors, tower_diameter, tower_height)
    # assert isinstance(result_numpy, np.ndarray)

    # Test Numba implementation
    # sm.use_numba = True
    result_numba = sm._calculate_tower_shadow_batch_numba(
        lines_3d, sun_vectors, tower_diameter, tower_height)
    assert isinstance(result_numba, np.ndarray)


def test_shadow_tracing(shadow_model):
    rec_x = np.array([12.1])
    rec_y = np.array([55.1])
    rec_z = np.array([0])
    wind_dir = np.array([[1, 0, 0]])
    sun_vectors = np.array([[[0, 1, 0.5]]])

    rotor_shadow, tower_shadow = shadow_model.shadow_tracing(
        rec_x, rec_y, rec_z, wind_dir, sun_vectors,
        mode="both",
        time_batch_size=100,
        receptor_batch_size=100,
        turbine_batch_size=1
    )
    assert isinstance(rotor_shadow, np.ndarray)
    assert isinstance(tower_shadow, np.ndarray)


def test_grid_calculations(shadow_model):
    grid = XYGrid(
        x=np.linspace(11.9, 12.1, 3),
        y=np.linspace(54.9, 55.1, 3),
        h=0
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
            src_crs="EPSG:3857"
        )

    with pytest.raises(ValueError, match="hub height cannot be less"):
        ShadowModel(
            src_x=[12.0],
            src_y=[55.0],
            src_h=40,
            turbine_diameter=90,
            tower_diameter=5,
            time=time,
            wind_direction=[0]
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--color=yes"])

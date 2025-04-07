import numpy as np
import pandas as pd
import pytest
import xarray as xr
from py_wake.flow_map import Points, XYGrid
from py_wake.shadow_models.shadow import ShadowModel


def test_shadow_model_init():
    """Test ShadowModel initialization and validation"""
    time = pd.date_range("2024-01-01", "2024-01-02", freq="1h", tz="UTC")

    # Test basic initialization
    sm = ShadowModel(
        src_x=[12.0],
        src_y=[55.0],
        src_h=100,
        turbine_diameter=90,
        tower_diameter=5,
        time=time,
        wind_direction=[0],
    )
    assert sm.src_crs == "EPSG:4326"
    assert sm.freq == 1.0

    # Test invalid CRS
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

    # Test hub height validation
    with pytest.raises(ValueError, match="hub height cannot be less"):
        ShadowModel(
            src_x=[12.0],
            src_y=[55.0],
            src_h=40,  # Too low for given diameter
            turbine_diameter=90,
            tower_diameter=5,
            time=time,
            wind_direction=[0]
        )

    # Test time sampling validation
    irregular_time = pd.DatetimeIndex(
        ['2024-01-01', '2024-01-02', '2024-01-05'])
    with pytest.raises(ValueError, match="Inconsistent sampling rate"):
        ShadowModel(
            src_x=[12.0],
            src_y=[55.0],
            src_h=100,
            turbine_diameter=90,
            tower_diameter=5,
            time=irregular_time,
            wind_direction=[0]
        )


def test_shadow_calculation_modes():
    """Test different shadow calculation modes"""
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

    grid = Points(x=[12.0], y=[55.1], h=[0])

    # Test rotor shadow
    result_rotor = sm.run(grid=grid, mode="rotor")
    assert "Rotor shadow" in result_rotor.dataset
    assert "Tower shadow" not in result_rotor.dataset

    # Test tower shadow
    result_tower = sm.run(grid=grid, mode="tower")
    assert "Tower shadow" in result_tower.dataset
    assert "Rotor shadow" not in result_tower.dataset

    # Test both shadows
    result_both = sm.run(grid=grid, mode="both")
    assert "Tower shadow" in result_both.dataset
    assert "Rotor shadow" in result_both.dataset

    # Test combined shadow
    result_combined = sm.run(grid=grid, mode="combined")
    assert "Combined shadow" in result_combined.dataset


def test_grid_calculations():
    """Test shadow calculations with different grid types"""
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

    # Test XYGrid
    grid = XYGrid(x=np.linspace(11.99, 12.01, 3),
                  y=np.linspace(54.99, 55.01, 3),
                  h=0)

    result = sm.run(grid=grid)
    assert isinstance(result.dataset, xr.Dataset)
    assert result.dataset.attrs["result_type"] == "ShadowMap"
    assert "x" in result.dataset.coords
    assert "y" in result.dataset.coords

    # Test Points
    grid = Points(x=[12.0], y=[55.1], h=[0])
    result = sm.run(grid=grid)
    assert isinstance(result.dataset, xr.Dataset)
    assert result.dataset.attrs["result_type"] == "ShadowResult"
    assert "wt" in result.dataset.coords
    assert "rec" in result.dataset.coords


def test_batch_processing():
    """Test batch processing functionality"""
    time = pd.date_range("2024-01-01", "2024-01-02", freq="1h", tz="UTC")
    sm = ShadowModel(
        src_x=np.array([12.0, 12.1]),  # Multiple turbines
        src_y=np.array([55.0, 55.1]),
        src_h=100,
        turbine_diameter=90,
        tower_diameter=5,
        time=time,
        wind_direction=[0],
    )

    # Create large grid to test batching
    rec_x = np.linspace(11.9, 12.2, 10)
    rec_y = np.linspace(54.9, 55.2, 10)
    grid = Points(x=rec_x, y=rec_y, h=[0] * 10)

    result = sm.run(grid=grid, mode="both")
    assert result.dataset.sizes["wt"] == 2
    assert result.dataset.sizes["rec"] == 10
    assert result.dataset.sizes["time"] == 25


def test_memory_warning():
    """Test memory warning for large calculations"""
    time = pd.date_range("2024-01-01", "2024-03-02",
                         freq="1min", tz="UTC")  # Many timesteps
    sm = ShadowModel(
        src_x=np.array([12.0] * 10),  # Many turbines
        src_y=np.array([55.0] * 10),
        src_h=100,
        turbine_diameter=90,
        tower_diameter=5,
        time=time,
        wind_direction=[0],
    )

    # Create large grid
    rec_x = np.linspace(11.9, 12.2, 100)
    rec_y = np.linspace(54.9, 55.2, 100)
    grid = Points(x=rec_x, y=rec_y, h=[0] * 100)

    with pytest.warns(RuntimeWarning, match="Large shadow arrays detected"):
        sm.result_size_check(len(time), 10, len(rec_x) * len(rec_y), "both")


def test_elevation_function():
    """Test custom elevation function"""
    def custom_elevation(x, y):
        return np.ones_like(x) * 10

    time = pd.date_range("2024-01-01", "2024-01-02", freq="1h", tz="UTC")
    sm = ShadowModel(
        src_x=[12.0],
        src_y=[55.0],
        src_h=100,
        turbine_diameter=90,
        tower_diameter=5,
        time=time,
        wind_direction=[0],
        elevation_function=custom_elevation,
    )

    grid = Points(x=[12.0], y=[55.1], h=[0])
    result = sm.run(grid=grid)
    assert "rec_h" in result.dataset

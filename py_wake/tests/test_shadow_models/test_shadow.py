import numpy as np
import pandas as pd
import pytest
from py_wake.shadow_models.shadow import ShadowModel
from py_wake.flow_map import Points, XYGrid
import xarray as xr
def test_shadow_model_init():
    # Test basic initialization
    time = pd.date_range("2024-01-01", "2024-01-02", freq="1h", tz="UTC")
    sm = ShadowModel(
        src_x=[12.0], 
        src_y=[55.0],
        src_h=100,
        turbine_diameter=90,
        tower_diameter=5,
        time=time,
        wind_direction=[0],
        src_crs="EPSG:4326"
    )
    assert sm.n_src == 1
    assert sm.freq == 1.0  # 1 sample per hour
    

def test_shadow_calculation_simple_case():
    """Test shadow calculation for a simple case with predictable results"""
    time = pd.DatetimeIndex(['2024-06-15 12:00:00'], tz='UTC') 
    sm = ShadowModel(
        src_x=[0.0],
        src_y=[55.0],
        src_h=100,
        turbine_diameter=100,
        tower_diameter=10,
        time=time,
        wind_direction=[0],
    )
    
    rec_x = [0.0]
    rec_y = [55.0003]
    rec_h = [0]
    
    result = sm.run(grid=Points(x=rec_x, y=rec_y, h=rec_h))
    assert result.dataset['Tower shadow'].values[0,0,0]
    assert result.dataset['Rotor shadow'].values[0,0,0]

def test_shadow_modes():
    """Test different shadow calculation modes"""
    time = pd.date_range("2024-01-01 12:00", "2024-01-01 13:00", freq="30min", tz="UTC")
    sm = ShadowModel(
        src_x=[12.0],
        src_y=[55.0],
        src_h=100,
        turbine_diameter=90,
        tower_diameter=5,
        time=time,
        wind_direction=[0],
    )
    
    rec_x = [12.0]
    rec_y = [55.1]
    rec_h = [0]
    grid = Points(x=rec_x, y=rec_y, h=rec_h)

    result_rotor = sm.run(grid=grid, mode="rotor")
    assert 'Rotor shadow' in result_rotor.dataset
    assert 'Tower shadow' not in result_rotor.dataset
    
    result_tower = sm.run(grid=grid, mode="tower")
    assert 'Tower shadow' in result_tower.dataset
    assert 'Rotor shadow' not in result_tower.dataset
    
    result_both = sm.run(grid=grid, mode="both")
    assert 'Tower shadow' in result_both.dataset
    assert 'Rotor shadow' in result_both.dataset
        
    result_combined = sm.run(grid=grid, mode="combined")
    assert 'Combined shadow' in result_combined.dataset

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
        elevation_function=custom_elevation
    )
    
    assert sm.src_z[0] == 110  # Base elevation (10) + hub height (100)

def test_grid_calculations():
    """Test shadow calculations with grid"""
    time = pd.date_range("2024-01-01 12:00", "2024-01-01 13:00", freq="30min", tz="UTC")
    sm = ShadowModel(
        src_x=[12.0],
        src_y=[55.0],
        src_h=100,
        turbine_diameter=90,
        tower_diameter=5,
        time=time,
        wind_direction=[0],
    )
    
    # Create a small grid around the turbine
    grid = XYGrid(
        x=np.linspace(11.99, 12.01, 3),
        y=np.linspace(54.99, 55.01, 3),
        h=0
    )
    
    result = sm.run(grid=grid)
    assert isinstance(result.dataset, xr.Dataset)
    assert result.dataset.attrs['result_type'] == 'ShadowMap'
    assert 'x' in result.dataset.coords
    assert 'y' in result.dataset.coords
    
    
    grid = Points(x=[12.0], y=[55.1], h=[0])
    
    result = sm.run(grid=grid)
    assert isinstance(result.dataset, xr.Dataset)
    assert result.dataset.attrs['result_type'] == 'ShadowResult'
    assert 'wt' in result.dataset.coords
    assert 'rec' in result.dataset.coords

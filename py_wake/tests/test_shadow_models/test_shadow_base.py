import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import os
import xarray as xr
from py_wake.flow_map import Points, XYGrid
from py_wake.shadow_models.shadow import ShadowModel
from py_wake.shadow_models.shadow_base import ShadowMap, ShadowResult


@pytest.fixture
def sample_shadow_map_dataset():
    time = pd.date_range("2024-01-01", "2024-01-02", freq="1h", tz="UTC")
    sm = ShadowModel(
        src_x=[12.0],
        src_y=[55.0],
        src_h=100,
        turbine_diameter=90,
        tower_diameter=5,
        time=time,
        wind_direction=[0] * 25,
    )
    grid = XYGrid(
        x=np.linspace(11.99, 12.01, 3), y=np.linspace(54.99, 55.01, 3), h=0
    )
    return sm.run(grid=grid)


@pytest.fixture
def sample_shadow_result_dataset():
    time = pd.date_range("2024-01-01", "2024-01-02", freq="1h", tz="UTC")
    sm = ShadowModel(
        src_x=[12.0],
        src_y=[55.0],
        src_h=100,
        turbine_diameter=90,
        tower_diameter=5,
        time=time,
        wind_direction=[0] * 25,
    )
    grid = Points(x=[12.0, 12.01], y=[55.1, 55.0], h=[0, 0])
    return sm.run(grid=grid)


@pytest.fixture
def complex_shadow_dataset():
    """Create a complex dataset for testing edge cases"""
    times = pd.date_range("2024-01-01", "2024-01-02", freq="1h", tz="UTC")
    x = np.linspace(10, 12, 10)
    y = np.linspace(50, 51, 10)
    wt = np.array([0, 1])
    rec = np.array([0, 1, 2])

    # Create data with NaN values and edge cases
    shadow_shape = (len(wt), len(rec), len(times))
    rotor_shadow = np.random.randint(0, 2, size=shadow_shape).astype(bool)
    tower_shadow = np.random.randint(0, 2, size=shadow_shape).astype(bool)
    combined_shadow = np.logical_or(rotor_shadow, tower_shadow)

    # Add some NaN values
    rotor_shadow[0, 0, 0] = np.nan
    tower_shadow[1, 1, 1] = np.nan

    ds = xr.Dataset(
        data_vars={
            "Rotor shadow": (["wt", "rec", "time"], rotor_shadow),
            "Tower shadow": (["wt", "rec", "time"], tower_shadow),
            "Combined shadow": (["wt", "rec", "time"], combined_shadow),
            "rec_x": (["rec"], [10, 11.1, 11.2]),  # Add NaN coordinate
            "rec_y": (["rec"], [50, 50.1, 51.2]),
            "src_x": (["wt"], [10.2, 11.8]),
            "src_y": (["wt"], [50.2, 50.8]),
            "x": (["x"], x),
            "y": (["y"], y)
        },
        coords={
            "wt": wt,
            "rec": rec,
            "time": times,
        },
        attrs={
            "mode": "both",
            "freq": 1.0,
            "tz": "UTC"
        }
    )
    return ds


def test_shadow_map_plot(sample_shadow_map_dataset):
    shadow_map = sample_shadow_map_dataset
    fig, ax = shadow_map.plot(show=False)
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    plt.close(fig)
    fig, ax = shadow_map.plot(
        cmap="RdBu",
        figsize=(8, 6),
        title="Custom Title",
        colorbar_label="Hours",
        source_style={"color": "red", "marker": "*"},
        levels=[0, 2, 4, 8, 16],
        show=False,
    )
    plt.close(fig)


def test_shadow_map_animation(sample_shadow_map_dataset):
    shadow_map = sample_shadow_map_dataset
    anim = shadow_map.animate(
        step=2,
        interval=200,
        title="Test Animation",
        legend_position="bottom",
        show=False,
    )
    assert anim is not None
    plt.close("all")
    custom_colors = [
        (0, 0, 0, 0),
        (1, 0, 0, 0.5),
        (0, 0, 1, 0.5),
        (0.5, 0, 0.5, 0.5),
    ]
    anim = shadow_map.animate(
        custom_colors=custom_colors, legend_position="right", show=False
    )
    plt.close("all")


def test_shadow_result_plot(sample_shadow_result_dataset):
    shadow_result = sample_shadow_result_dataset
    fig, ax = shadow_result.plot(show=False)
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    plt.close(fig)
    fig, ax = shadow_result.plot(
        figsize=(12, 8),
        title="Custom Result Plot",
        cmap="plasma",
        marker_size=150,
        annotate=True,
        aspect="auto",
        show=False,
    )
    plt.close(fig)


def test_shadow_result_calendar(sample_shadow_result_dataset):
    shadow_result = sample_shadow_result_dataset
    fig, axes = shadow_result.calendar(
        hour_range=(6, 18),
        title="Shadow Calendar",
        receptor_labels=["R1", "R2"],
        turbine_labels=["T1"],
        show=False,
    )
    assert isinstance(fig, plt.Figure)
    assert isinstance(axes, np.ndarray)
    plt.close(fig)


def test_plot_save_functionality(
    sample_shadow_map_dataset, sample_shadow_result_dataset, tmp_path
):
    shadow_map = sample_shadow_map_dataset
    shadow_result = sample_shadow_result_dataset
    map_path = tmp_path / "shadow_map.png"
    shadow_map.plot(save_path=str(map_path), show=False)
    assert map_path.exists()
    result_path = tmp_path / "shadow_result.png"
    shadow_result.plot(save_path=str(result_path), show=False)
    assert result_path.exists()
    calendar_path = tmp_path / "shadow_calendar.png"
    shadow_result.calendar(save_path=str(calendar_path), show=False)
    assert calendar_path.exists()


def test_animation_save(sample_shadow_map_dataset, tmp_path):
    shadow_map = sample_shadow_map_dataset
    gif_path = tmp_path / "animation.gif"
    shadow_map.animate(save_path=str(gif_path), show=False)
    assert gif_path.exists()
    try:
        mp4_path = tmp_path / "animation.mp4"
        shadow_map.animate(save_path=str(mp4_path), show=False)
        assert mp4_path.exists()
    except Exception as e:
        pytest.skip(f"MP4 saving failed (possibly no ffmpeg): {e}")


def test_shadow_base_invalid_mode():
    ds = xr.Dataset(attrs={"mode": "invalid", "freq": 1.0})
    shadow = ShadowMap(ds)
    with pytest.raises(ValueError):
        shadow.get_combined_shadow()


def test_shadow_base_attribute_error():
    ds = xr.Dataset(attrs={"mode": "both", "freq": 1.0})
    shadow = ShadowMap(ds)
    with pytest.raises(AttributeError):
        shadow.nonexistent_attribute


def test_shadow_base_item_access():
    ds = xr.Dataset(
        data_vars={"test": (["x"], [1, 2, 3])},
        attrs={"mode": "both", "freq": 1.0},
    )
    shadow = ShadowMap(ds)
    assert np.array_equal(shadow["test"], [1, 2, 3])


def test_shadow_map_save_load(sample_shadow_map_dataset, tmp_path):
    shadow_map = ShadowMap(sample_shadow_map_dataset)
    save_path = tmp_path / "test_shadow"
    shadow_map.save(save_path)
    assert os.path.exists(save_path.with_suffix(".nc"))
    with pytest.raises(FileNotFoundError):
        ShadowMap.load(tmp_path / "nonexistent.nc")
    loaded_map = ShadowMap.load(save_path.with_suffix(".nc"))
    assert isinstance(loaded_map, ShadowMap)
    assert loaded_map.mode == shadow_map.mode


def test_shadow_map_plot_edge_cases(sample_shadow_map_dataset):
    shadow_map = ShadowMap(sample_shadow_map_dataset)
    fig, ax = shadow_map.plot(levels=[0, 1, 2, 4, 8], show=False)
    plt.close(fig)


def test_shadow_result_plot_edge_cases(sample_shadow_result_dataset):
    shadow_result = ShadowResult(sample_shadow_result_dataset)
    ds_nan = sample_shadow_result_dataset.copy()
    ds_nan["src_x"] = ds_nan["src_x"].where(ds_nan["src_x"] < 0)
    shadow_result_nan = ShadowResult(ds_nan)
    fig, ax = shadow_result_nan.plot(show=False)
    plt.close(fig)
    fig, ax = shadow_result.plot(
        title="Custom Title",
        marker_size=200,
        annotate=True,
        aspect="auto",
        show=False,
    )
    plt.close(fig)


def test_shadow_result_calendar_edge_cases(sample_shadow_result_dataset):
    shadow_result = ShadowResult(sample_shadow_result_dataset)
    fig, axes = shadow_result.calendar(hour_range=(6, 18), show=False)
    plt.close(fig)
    fig, axes = shadow_result.calendar(
        receptor_labels=["R1", "R2"], turbine_labels=["T1"], show=False
    )
    plt.close(fig)
    with pytest.raises(
        ValueError,
        match="Length of receptor_labels must match number of receptors",
    ):
        shadow_result.calendar(receptor_labels=["R1"], show=False)


def test_collapse_methods_edge_cases(sample_shadow_map_dataset):
    ds_no_time = sample_shadow_map_dataset.isel(time=slice(0, 0))
    shadow_no_time = ShadowMap(ds_no_time)
    shadow_no_time.collapse_time()
    assert shadow_no_time.dataset.sizes["time"] == 1
    ds_single_wt = sample_shadow_map_dataset.isel(wt=[0])
    shadow_single_wt = ShadowMap(ds_single_wt)
    result = shadow_single_wt.collapse_turbine()
    assert result.dataset.sizes["wt"] == 1
    ds_invalid = sample_shadow_map_dataset.copy()
    ds_invalid.attrs["mode"] = "invalid"
    shadow_invalid = ShadowMap(ds_invalid)
    with pytest.raises(ValueError):
        shadow_invalid.collapse_shadow_type()


def test_sel_method_error_handling(sample_shadow_map_dataset):
    """Test sel method error handling (lines 57-61, 103-108)"""
    shadow_map = ShadowMap(sample_shadow_map_dataset)

    # Test with invalid coordinate
    with pytest.raises(KeyError):
        shadow_map.sel(invalid_coord=1)

    # Test with out of bounds selection
    with pytest.raises(Exception):
        shadow_map.sel(time='2025-01-01')


def test_get_shadow_data_errors(sample_shadow_map_dataset):
    """Test shadow data retrieval errors (lines 119-120, 134-163)"""
    ds = sample_shadow_map_dataset.copy()

    # Test missing shadow data
    ds = ds.drop_vars(['Rotor shadow'])
    shadow = ShadowMap(ds)
    with pytest.raises(KeyError):
        shadow.get_rotor_shadow()


def test_shadow_type_conversion(complex_shadow_dataset):
    """Test shadow type conversion (lines 179-189)"""

    # Test different modes
    for mode in ['combined', 'both', 'rotor', 'tower']:
        ds = complex_shadow_dataset.copy()
        ds.attrs['mode'] = mode
        shadow_mode = ShadowMap(ds)
        combined = shadow_mode.get_combined_shadow()
        assert isinstance(combined, xr.DataArray)


def test_shadow_data_handling(sample_shadow_map_dataset):
    """Test complex shadow data handling (lines 201-227)"""
    # Test collapse with NaN values
    ds = sample_shadow_map_dataset.copy()
    ds['Rotor shadow'][:, 0, 0] = np.nan
    shadow_nan = ShadowMap(ds)
    collapsed = shadow_nan.collapse_turbine()
    assert isinstance(collapsed, ShadowMap)


def test_file_operations(sample_shadow_map_dataset, tmp_path):
    """Test file operations (lines 249-254, 266-267)"""
    shadow = ShadowMap(sample_shadow_map_dataset)

    # Test save with non-existent directory
    invalid_path = tmp_path / "nonexistent" / "test.nc"
    with pytest.raises(Exception):
        shadow.save(invalid_path)

    # Test load with invalid file
    with pytest.raises(FileNotFoundError):
        ShadowMap.load(tmp_path / "nonexistent.nc")


def test_animation_error_handling(sample_shadow_map_dataset):
    """Test animation error handling (lines 367-368, 380-381)"""
    shadow = ShadowMap(sample_shadow_map_dataset)

    # Test animation save with invalid path
    with pytest.raises(Exception):
        shadow.animate(save_path="/invalid/path/anim.gif")


def test_plot_error_handling(sample_shadow_map_dataset):
    """Test plot error handling (lines 438-439, 444-445)"""
    shadow = ShadowMap(sample_shadow_map_dataset)

    # Test plot save with invalid path
    with pytest.raises(Exception):
        shadow.plot(save_path="/invalid/path/plot.png", show=False)


def test_calendar_validation(sample_shadow_result_dataset):
    """Test calendar validation (lines 504-505)"""
    shadow = ShadowResult(sample_shadow_result_dataset)

    # Test invalid hour range
    with pytest.raises(ValueError):
        shadow.calendar(hour_range=(25, 30), show=False)

    # Test invalid hour range order
    with pytest.raises(ValueError):
        shadow.calendar(hour_range=(18, 6), show=False)


def test_complex_calendar_scenarios(complex_shadow_dataset):
    """Test complex calendar scenarios (lines 793-831, 879-883)"""
    shadow = ShadowResult(complex_shadow_dataset)

    # Test calendar with custom labels
    fig, axes = shadow.calendar(
        hour_range=(6, 18),
        show=False
    )
    plt.close(fig)

    # Test calendar with different modes
    for mode in ['combined', 'both', 'rotor', 'tower']:
        ds = complex_shadow_dataset.copy()
        ds.attrs['mode'] = mode
        shadow_mode = ShadowResult(ds)
        fig, axes = shadow_mode.calendar(show=False)
        plt.close(fig)


def test_complex_data_operations(complex_shadow_dataset):
    """Test complex data operations (lines 38-41, 180-187, 209-217)"""

    # Test with missing data
    ds = complex_shadow_dataset.copy()
    ds = ds.drop_vars(['Combined shadow', "Rotor shadow"])
    shadow_missing = ShadowMap(ds)
    with pytest.raises(KeyError):
        shadow_missing.get_combined_shadow()

    # Test shadow type conversion with edge cases
    ds.attrs['mode'] = 'invalid'
    shadow_invalid = ShadowMap(ds)
    with pytest.raises(ValueError):
        shadow_invalid.get_combined_shadow()


def test_visualization_edge_cases(sample_shadow_result_dataset):
    """Test visualization edge cases (lines 335-336, 431-432, 437-438, 443)"""
    shadow = ShadowResult(sample_shadow_result_dataset)

    # Test with NaN coordinates
    ds = sample_shadow_result_dataset.copy()
    ds['rec_x'] = ds['rec_x'].where(ds['rec_x'] < 0)
    shadow_nan = ShadowResult(ds)
    fig, ax = shadow_nan.plot(show=False)
    plt.close(fig)

    # Test save with invalid path
    with pytest.raises(Exception):
        shadow.plot(save_path='/invalid/path/test.png')


def test_calendar_complex_scenarios(sample_shadow_result_dataset):
    """Test calendar complex scenarios (lines 790, 825, 969, 975, 996-998, 1004)"""
    shadow = ShadowResult(sample_shadow_result_dataset)

    # Test with single date
    ds = sample_shadow_result_dataset.copy()
    ds = ds.isel(time=slice(0, 1))
    shadow_single = ShadowResult(ds)
    fig, axes = shadow_single.calendar(show=False)
    plt.close(fig)

    # Test with different date ranges
    times = pd.date_range('2024-01-01', periods=7*24, freq='H')  # 1 week
    ds['time'] = times
    shadow_week = ShadowResult(ds)
    fig, axes = shadow_week.calendar(show=False)
    plt.close(fig)

    times = pd.date_range('2024-01-01', periods=60*24, freq='H')  # 60 days
    ds['time'] = times
    shadow_month = ShadowResult(ds)
    fig, axes = shadow_month.calendar(show=False)
    plt.close(fig)


def test_legend_handling(sample_shadow_result_dataset):
    """Test legend handling (lines 1015-1023, 1040, 1050, 1087)"""
    shadow = ShadowResult(sample_shadow_result_dataset)

    # Test with custom turbine and receptor labels
    fig, axes = shadow.calendar(
        turbine_labels=['T1'],
        receptor_labels=['R1', 'R2'],
        show=False
    )
    plt.close(fig)

    # Test with empty legend items
    ds = sample_shadow_result_dataset.copy()
    ds = ds.isel(wt=slice(0, 1))  # Single turbine
    shadow_single = ShadowResult(ds)
    fig, axes = shadow_single.calendar(show=False)
    plt.close(fig)

    # Test plot with custom styling
    fig, ax = shadow.plot(
        marker_size=200,
        annotate=True,
        show=False
    )
    plt.close(fig)


def test_error_conditions(sample_shadow_result_dataset):
    """Test error conditions (lines 152, 158, 469-471, 497-498, 552, 604, 746)"""
    shadow = ShadowResult(sample_shadow_result_dataset)

    # Test with invalid data
    ds = sample_shadow_result_dataset.copy()
    ds.attrs['freq'] = -1
    with pytest.raises(ValueError):
        ShadowResult(ds)

    # Test with invalid coordinates
    ds = sample_shadow_result_dataset.copy()
    ds = ds.drop_vars(['rec_x'])
    shadow_invalid = ShadowResult(ds)
    with pytest.raises(KeyError):
        shadow_invalid.plot()


def test_sel_function(sample_shadow_map_dataset):
    """Test sel function (lines 38-41)"""
    shadow = ShadowMap(sample_shadow_map_dataset)

    # Test selection with time
    selected = shadow.sel(time="2024-01-01 12:00")
    assert len(selected.dataset.time) == 1

    # Test selection maintains dimensions
    assert set(selected.dataset.dims) == set(shadow.dataset.dims)

    # Test selection with multiple coordinates
    multi_selected = shadow.sel(
        time=slice("2024-01-01 12:00", "2024-01-01 14:00"),
        wt=0
    )
    assert len(multi_selected.dataset.time) == 3
    assert len(multi_selected.dataset.wt) == 1
    assert set(multi_selected.dataset.dims) == set(shadow.dataset.dims)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--color=yes"])

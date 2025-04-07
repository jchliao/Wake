import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from py_wake.flow_map import Points, XYGrid
from py_wake.shadow_models.shadow import ShadowModel


@pytest.fixture
def sample_shadow_map_dataset():
    """Create a sample dataset for testing"""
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

    grid = XYGrid(x=np.linspace(11.99, 12.01, 3),
                  y=np.linspace(54.99, 55.01, 3),
                  h=0)

    return sm.run(grid=grid)


@pytest.fixture
def sample_shadow_result_dataset():
    """Create a sample dataset for testing"""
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


def test_shadow_map_plot(sample_shadow_map_dataset):
    """Test ShadowMap plotting functionality"""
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
        show=False
    )
    plt.close(fig)


def test_shadow_map_animation(sample_shadow_map_dataset):
    """Test ShadowMap animation functionality"""
    shadow_map = sample_shadow_map_dataset

    anim = shadow_map.animate(
        step=2,
        interval=200,
        title="Test Animation",
        legend_position="bottom",
        show=False
    )
    assert anim is not None
    plt.close('all')

    custom_colors = [(0, 0, 0, 0), (1, 0, 0, 0.5),
                     (0, 0, 1, 0.5), (0.5, 0, 0.5, 0.5)]
    anim = shadow_map.animate(
        custom_colors=custom_colors,
        legend_position="right",
        show=False
    )
    plt.close('all')


def test_shadow_result_plot(sample_shadow_result_dataset):
    """Test ShadowResult plotting functionality"""
    shadow_result = sample_shadow_result_dataset

    fig, ax = shadow_result.plot(show=False)
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    plt.close(fig)

    fig, ax = shadow_result.plot(
        figsize=(12, 8),
        title="Custom Result Plot",
        colormap="plasma",
        marker_size=150,
        annotate=True,
        aspect="auto",
        show=False
    )
    plt.close(fig)


def test_shadow_result_calendar(sample_shadow_result_dataset):
    """Test ShadowResult calendar visualization"""
    shadow_result = sample_shadow_result_dataset

    fig, axes = shadow_result.calendar(
        hour_range=(6, 18),
        title="Shadow Calendar",
        receptor_labels=["R1", "R2"],
        turbine_labels=["T1"],
        show=False
    )
    assert isinstance(fig, plt.Figure)
    assert isinstance(axes, np.ndarray)
    plt.close(fig)


def test_plot_save_functionality(sample_shadow_map_dataset, sample_shadow_result_dataset, tmp_path):
    """Test saving plots to files"""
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
    """Test saving animations"""
    shadow_map = sample_shadow_map_dataset

    gif_path = tmp_path / "animation.gif"
    anim = shadow_map.animate(save_path=str(gif_path), show=False)
    assert gif_path.exists()

    try:
        mp4_path = tmp_path / "animation.mp4"
        anim = shadow_map.animate(save_path=str(mp4_path), show=False)
        assert mp4_path.exists()
    except Exception as e:
        pytest.skip(f"MP4 saving failed (possibly no ffmpeg): {e}")

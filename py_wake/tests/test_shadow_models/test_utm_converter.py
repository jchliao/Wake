import numpy as np
import pytest
from py_wake.shadow_models.utm_converter import CoordinateConverter


def test_init():
    """Test initialization and basic properties"""
    conv = CoordinateConverter([12.0], [55.0], "EPSG:4326")
    assert conv.crs == "EPSG:4326"
    assert np.all(conv.x == [12.0])
    assert np.all(conv.y == [55.0])


def test_from_latlon():
    """Test creation from latitude/longitude"""
    conv = CoordinateConverter.from_latlon([55.0], [12.0])
    assert conv.crs == "EPSG:4326"
    assert np.all(conv.x == [12.0])
    assert np.all(conv.y == [55.0])


def test_coordinate_validation():
    """Test coordinate validation"""
    with pytest.raises(ValueError, match="latitude out of range"):
        CoordinateConverter._check_latlon([85.0], [12.0])

    with pytest.raises(ValueError, match="longitude out of range"):
        CoordinateConverter._check_latlon([55.0], [181.0])

    with pytest.raises(ValueError, match="easting out of range"):
        CoordinateConverter._check_utm([99999], [5000000])

    with pytest.raises(ValueError, match="northing out of range"):
        CoordinateConverter._check_utm([500000], [-1])


def test_zone_handling():
    """Test UTM zone handling"""
    with pytest.raises(ValueError, match="zone number out of range"):
        CoordinateConverter._check_zone(0)

    with pytest.raises(ValueError, match="zone letter out of range"):
        CoordinateConverter._check_zone(32, "A")

    conv = CoordinateConverter([12.0], [55.0], "EPSG:4326")
    assert conv.get_zone_num([60.0], [6.0]) == 32  # Norway exception
    assert conv.get_zone_num([75.0], [8.0]) == 31  # Svalbard exception


def test_coordinate_conversion():
    """Test coordinate conversion between systems"""
    conv = CoordinateConverter([12.1], [55.0], "EPSG:4326")
    e, n, zone, hemi = conv.to_utm()
    assert zone == 33
    assert hemi == "N"

    utm_conv = CoordinateConverter(
        e, n, f"+proj=utm +zone={zone} +ellps=WGS84 +datum=WGS84 +units=m +no_defs")
    lon, lat = utm_conv.to_wgs84()
    np.testing.assert_almost_equal(lon, [12.1], decimal=4)
    np.testing.assert_almost_equal(lat, [55.0], decimal=4)


def test_batch_conversion():
    """Test conversion of multiple coordinates"""
    lons = np.array([12.0, 13.0])
    lats = np.array([55.0, 56.0])
    conv = CoordinateConverter(lons, lats, "EPSG:4326")
    e, n, zone, hemi = conv.to_utm()
    assert len(e) == 2
    assert len(n) == 2


def test_edge_cases():
    """Test edge cases and special situations"""
    conv = CoordinateConverter([179.0], [0.0], "EPSG:4326")
    e, n, zone, hemi = conv.to_utm()
    assert zone == 60

    conv = CoordinateConverter([0.0], [0.0], "EPSG:4326")
    e, n, zone, hemi = conv.to_utm()
    assert zone == 31


def test_crs_properties():
    """Test CRS-related properties and methods"""
    conv = CoordinateConverter([12.5], [55.0], "EPSG:4326")
    utm_crs, zone, hemi = conv.get_utm_crs()
    assert "proj=utm" in utm_crs
    assert zone == 33
    assert hemi == "N"

    assert conv.utm_zone == 33
    assert conv.utm_hemi == "N"


def test_error_handling():
    """Test error handling"""
    conv = CoordinateConverter([12.0], [55.0], "EPSG:4326")

    with pytest.raises(ValueError, match="Conversion .* not supported"):
        conv.to_crs("INVALID:CRS")

    with pytest.raises(ValueError, match="latitudes must all have the same sign"):
        conv = CoordinateConverter([12.0, 12.0], [55.0, -55.0], "EPSG:4326")
        conv.to_utm()

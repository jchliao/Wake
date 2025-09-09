import numpy as np
import pytest

from py_wake.shadow_models.utm_converter import CoordinateConverter

LAT_LON = (51.5074, -0.1278)
UTM_ZONE_EXPECTED = 30
UTM_HEMI_EXPECTED = "N"
UTM_E_EXPECTED = 699316.0
UTM_N_EXPECTED = 5710164.0
LONDON_UTM_CRS = "+proj=utm +zone=30 N +ellps=WGS84 +datum=WGS84 +units=m +no_defs"
LAT_SYD = -33.8688
LON_SYD = 151.2093
UTM_ZONE_SYD = 56
UTM_HEMI_SYD = "S"
UTM_E_SYD = 334369.0
UTM_N_SYD = 6250948.0
SYDNEY_UTM_CRS = "+proj=utm +zone=56 +south +ellps=WGS84 +datum=WGS84 +units=m +no_defs"


@pytest.fixture
def wgs_converter():
    return CoordinateConverter.from_latlon(LAT_LON[0], LAT_LON[1])


@pytest.fixture
def wgs_converter_sydney():
    return CoordinateConverter.from_latlon(LAT_SYD, LON_SYD)


@pytest.fixture
def utm_converter():
    return CoordinateConverter(UTM_E_EXPECTED, UTM_N_EXPECTED, LONDON_UTM_CRS)


@pytest.fixture
def utm_converter_sydney():
    return CoordinateConverter(UTM_E_SYD, UTM_N_SYD, SYDNEY_UTM_CRS)


def test_initialization():
    x, y = 10, 20
    crs = "EPSG:4326"
    converter = CoordinateConverter(x, y, crs)
    assert isinstance(converter.x, np.ndarray)
    assert isinstance(converter.y, np.ndarray)
    assert converter.x == x
    assert converter.y == y
    assert converter.crs == crs
    assert converter._wgs_cache is None
    x_arr, y_arr = [10, 11], [20, 21]
    converter_arr = CoordinateConverter(x_arr, y_arr, crs)
    np.testing.assert_array_equal(converter_arr.x, np.array(x_arr))
    np.testing.assert_array_equal(converter_arr.y, np.array(y_arr))


def test_from_latlon():
    lat, lon = LAT_LON
    converter = CoordinateConverter.from_latlon(lat, lon)
    assert converter.crs == CoordinateConverter.WGS84
    assert converter.x == lon
    assert converter.y == lat
    assert isinstance(converter.x, np.ndarray)
    assert isinstance(converter.y, np.ndarray)


def test_check_latlon_valid():
    CoordinateConverter._check_latlon(0, 0)
    CoordinateConverter._check_latlon(84, 179.9)
    CoordinateConverter._check_latlon(-80, -180)
    CoordinateConverter._check_latlon([0, 10], [0, -10])


def test_check_latlon_invalid():
    with pytest.raises(ValueError, match="latitude out of range"):
        CoordinateConverter._check_latlon(-81, 0)
    with pytest.raises(ValueError, match="latitude out of range"):
        CoordinateConverter._check_latlon(85, 0)
    with pytest.raises(ValueError, match="longitude out of range"):
        CoordinateConverter._check_latlon(0, -181)
    with pytest.raises(ValueError, match="longitude out of range"):
        CoordinateConverter._check_latlon(0, 180)
    with pytest.raises(ValueError, match="latitude out of range"):
        CoordinateConverter._check_latlon([-70, -85], [0, 0])


def test_check_utm_valid():
    CoordinateConverter._check_utm(500000, 5000000)
    CoordinateConverter._check_utm(100000, 0)
    CoordinateConverter._check_utm(999999, 10000000)
    CoordinateConverter._check_utm(
        [500000, 600000], [1000000, 2000000])


def test_check_utm_invalid():
    with pytest.raises(ValueError, match="easting out of range"):
        CoordinateConverter._check_utm(99999, 5000000)
    with pytest.raises(ValueError, match="easting out of range"):
        CoordinateConverter._check_utm(1000000, 5000000)
    with pytest.raises(ValueError, match="northing out of range"):
        CoordinateConverter._check_utm(500000, -1)
    with pytest.raises(ValueError, match="northing out of range"):
        CoordinateConverter._check_utm(500000, 10000001)
    with pytest.raises(ValueError, match="easting out of range"):
        CoordinateConverter._check_utm(
            [500000, 99999], [1000000, 2000000])


def test_check_utm_non_strict():
    CoordinateConverter._check_utm(99999, 5000000, strict=False)
    CoordinateConverter._check_utm(1000000, 5000000, strict=False)
    CoordinateConverter._check_utm(500000, -1, strict=False)
    CoordinateConverter._check_utm(500000, 10000001, strict=False)


def test_check_zone_valid():
    CoordinateConverter._check_zone(1)
    CoordinateConverter._check_zone(60)
    CoordinateConverter._check_zone(30, 'N')
    CoordinateConverter._check_zone(30, 'C')
    CoordinateConverter._check_zone(30, 'X')


def test_check_zone_invalid():
    with pytest.raises(ValueError, match="zone number out of range"):
        CoordinateConverter._check_zone(0)
    with pytest.raises(ValueError, match="zone number out of range"):
        CoordinateConverter._check_zone(61)
    with pytest.raises(ValueError, match="zone letter out of range"):
        CoordinateConverter._check_zone(30, 'A')
    with pytest.raises(ValueError, match="zone letter out of range"):
        CoordinateConverter._check_zone(30, 'Y')
    with pytest.raises(ValueError, match="zone letter out of range"):
        CoordinateConverter._check_zone(30, 'I')
    with pytest.raises(ValueError, match="zone letter out of range"):
        CoordinateConverter._check_zone(30, 'O')


def test_zone_to_lon():
    assert CoordinateConverter.zone_to_lon(1) == -177
    assert CoordinateConverter.zone_to_lon(30) == -3
    assert CoordinateConverter.zone_to_lon(31) == 3
    assert CoordinateConverter.zone_to_lon(60) == 177


def test_norm_angle():
    assert np.isclose(CoordinateConverter._norm_angle(0), 0)
    assert np.isclose(CoordinateConverter._norm_angle(np.pi), -np.pi)
    assert np.isclose(CoordinateConverter._norm_angle(-np.pi), -np.pi)
    assert np.isclose(CoordinateConverter._norm_angle(
        np.pi + 0.1), -np.pi + 0.1)
    assert np.isclose(
        CoordinateConverter._norm_angle(-np.pi - 0.1), np.pi - 0.1)
    assert np.isclose(CoordinateConverter._norm_angle(2 * np.pi), 0)
    assert np.isclose(CoordinateConverter._norm_angle(-2 * np.pi), 0)


def test_has_mixed_signs():
    assert CoordinateConverter._has_mixed_signs([1, -1]) is np.True_
    assert CoordinateConverter._has_mixed_signs([-1, 0, 1]) is np.True_
    assert CoordinateConverter._has_mixed_signs([1, 2, 3]) is np.False_
    assert CoordinateConverter._has_mixed_signs([-1, -2, -3]) is np.False_
    assert CoordinateConverter._has_mixed_signs(
        [0, 1, 2]) is np.False_
    assert CoordinateConverter._has_mixed_signs([-1, -2, 0]) is np.True_
    assert CoordinateConverter._has_mixed_signs([0]) is np.False_
    assert CoordinateConverter._has_mixed_signs(0) is np.False_
    assert CoordinateConverter._has_mixed_signs(5) is np.False_
    assert CoordinateConverter._has_mixed_signs(-5) is np.False_


@pytest.mark.parametrize("lat, lon, expected_zone", [
    (50, 0, 31),
    (50, -1, 30),
    (50, 179, 60),
    (50, -179, 1),
    (60, 5, 32),
    (60, 10, 32),
    (75, 5, 31),
    (75, 10, 33),
    (75, 25, 35),
    (75, 35, 37),
    ([50, 51], [0, 1], 31),
])
def test_get_zone_num(lat, lon, expected_zone):
    assert CoordinateConverter.get_zone_num(lat, lon) == expected_zone


@pytest.mark.parametrize("lat, expected_letter", [
    (-80, 'C'),
    (-79, 'C'),
    (-72, 'D'),
    (-71, 'D'),
    (0, 'N'),
    (8, 'P'),
    (71, 'W'),
    (72, 'X'),
    (84, 'X'),
    ([-10, -20], 'L'),
])
def test_get_zone_letter(lat, expected_letter):
    assert CoordinateConverter.get_zone_letter(lat) == expected_letter


def test_get_zone_letter_invalid():
    assert CoordinateConverter.get_zone_letter(-81) is None
    assert CoordinateConverter.get_zone_letter(85) is None
    assert CoordinateConverter.get_zone_letter([]) is None


def test_ll_to_utm_basic(wgs_converter):
    e, n, zone, zl = wgs_converter._ll_to_utm(wgs_converter.y, wgs_converter.x)
    assert zone == UTM_ZONE_EXPECTED
    assert zl == 'U'
    assert np.isclose(e, UTM_E_EXPECTED, atol=1)
    assert np.isclose(n, UTM_N_EXPECTED, atol=1)


def test_ll_to_utm_southern(wgs_converter_sydney):
    e, n, zone, zl = wgs_converter_sydney._ll_to_utm(
        wgs_converter_sydney.y, wgs_converter_sydney.x)
    assert zone == UTM_ZONE_SYD
    assert zl == 'H'
    assert np.isclose(e, UTM_E_SYD, atol=1)
    assert np.isclose(n, UTM_N_SYD, atol=1)
    assert n > 1000000


def test_ll_to_utm_force_zone(wgs_converter):
    e, n, zone, zl = wgs_converter._ll_to_utm(
        wgs_converter.y, wgs_converter.x, force_zone=31)
    assert zone == 31
    assert zl == 'U'
    assert not np.isclose(e, UTM_E_EXPECTED, atol=1)
    assert not np.isclose(n, UTM_N_EXPECTED, atol=1)


def test_ll_to_utm_force_n(wgs_converter_sydney):
    e, n, zone, zl = wgs_converter_sydney._ll_to_utm(
        wgs_converter_sydney.y, wgs_converter_sydney.x, force_n=True
    )
    assert zone == UTM_ZONE_SYD
    assert zl is None
    assert n < 10000000


def test_ll_to_utm_force_zl(wgs_converter):
    e, n, zone, zl = wgs_converter._ll_to_utm(
        wgs_converter.y, wgs_converter.x, force_zone=30, force_zl='K'
    )
    assert zone == 30
    assert zl == 'K'
    assert np.isclose(e, UTM_E_EXPECTED, atol=1)
    assert not np.isclose(n, UTM_N_EXPECTED, atol=1)


def test_ll_to_utm_force_zl_and_n_error(wgs_converter):
    with pytest.raises(ValueError, match="set either force_zl or force_n"):
        wgs_converter._ll_to_utm(
            wgs_converter.y, wgs_converter.x, force_zl='N', force_n=True)


def test_ll_to_utm_mixed_signs_error(wgs_converter):
    lat = [10, -10]
    lon = [0, 0]
    with pytest.raises(ValueError, match="latitudes must all have the same sign"):
        wgs_converter._ll_to_utm(lat, lon)


def test_utm_to_ll_basic(utm_converter):
    lat, lon = utm_converter._utm_to_ll(
        utm_converter.x, utm_converter.y, UTM_ZONE_EXPECTED, northern=True)
    assert np.isclose(lat, LAT_LON[0], atol=1e-5)
    assert np.isclose(lon, LAT_LON[1], atol=1e-5)


def test_utm_to_ll_southern(utm_converter_sydney):
    lat, lon = utm_converter_sydney._utm_to_ll(
        utm_converter_sydney.x, utm_converter_sydney.y, UTM_ZONE_SYD, northern=False
    )
    assert np.isclose(lat, LAT_SYD, atol=1e-5)
    assert np.isclose(lon, LON_SYD, atol=1e-5)
    lat_zl, lon_zl = utm_converter_sydney._utm_to_ll(
        utm_converter_sydney.x, utm_converter_sydney.y, UTM_ZONE_SYD, zl='H'
    )
    assert np.isclose(lat_zl, LAT_SYD, atol=1e-5)
    assert np.isclose(lon_zl, LON_SYD, atol=1e-5)


def test_utm_to_ll_errors(utm_converter):
    with pytest.raises(ValueError, match="either zl or northern needs to be set"):
        utm_converter._utm_to_ll(
            utm_converter.x, utm_converter.y, UTM_ZONE_EXPECTED)
    with pytest.raises(ValueError, match="set either zl or northern, but not both"):
        utm_converter._utm_to_ll(
            utm_converter.x, utm_converter.y, UTM_ZONE_EXPECTED, zl='U', northern=True)
    with pytest.raises(ValueError, match="easting out of range"):
        utm_converter._utm_to_ll(
            10, utm_converter.y, UTM_ZONE_EXPECTED, northern=True, strict=True)
    lat, lon = utm_converter._utm_to_ll(
        10, utm_converter.y, UTM_ZONE_EXPECTED, northern=True, strict=False)
    assert lat is not None


def test_round_trip_conversion(wgs_converter):
    e, n, zone, zl = wgs_converter._ll_to_utm(wgs_converter.y, wgs_converter.x)
    lat_rt, lon_rt = wgs_converter._utm_to_ll(e, n, zone, zl=zl)
    assert np.allclose(wgs_converter.y, lat_rt)
    assert np.allclose(wgs_converter.x, lon_rt)


def test_to_crs_wgs_to_utm(wgs_converter):
    target_crs = f"+proj=utm +zone={UTM_ZONE_EXPECTED} +ellps=WGS84 +units=m"
    e, n = wgs_converter.to_crs(target_crs)
    assert np.isclose(e, UTM_E_EXPECTED, atol=1)
    assert np.isclose(n, UTM_N_EXPECTED, atol=1)


def test_to_crs_wgs_to_utm_southern(wgs_converter_sydney):
    target_crs = f"+proj=utm +zone={UTM_ZONE_SYD} +south +ellps=WGS84 +units=m"
    e, n = wgs_converter_sydney.to_crs(target_crs)
    assert np.isclose(e, UTM_E_SYD, atol=1)
    assert np.isclose(n, UTM_N_SYD, atol=1)


def test_to_crs_utm_to_wgs(utm_converter):
    lon, lat = utm_converter.to_crs(CoordinateConverter.WGS84)
    assert np.isclose(lat, LAT_LON[0], atol=1e-5)
    assert np.isclose(lon, LAT_LON[1], atol=1e-5)


def test_to_crs_utm_to_wgs_southern(utm_converter_sydney):
    lon, lat = utm_converter_sydney.to_crs(CoordinateConverter.WGS84)
    assert np.isclose(lat, LAT_SYD, atol=1e-5)
    assert np.isclose(lon, LON_SYD, atol=1e-5)


def test_to_crs_identity(wgs_converter, utm_converter):
    lon, lat = wgs_converter.to_crs(CoordinateConverter.WGS84)
    assert lon == wgs_converter.x
    assert lat == wgs_converter.y
    e, n = utm_converter.to_crs(LONDON_UTM_CRS)
    assert e == utm_converter.x
    assert n == utm_converter.y


def test_to_crs_errors(wgs_converter, utm_converter):
    with pytest.raises(ValueError, match="UTM zone not specified in target CRS"):
        wgs_converter.to_crs("+proj=utm +ellps=WGS84")
    utm_converter_no_zone = CoordinateConverter(
        500000, 5000000, "+proj=utm +ellps=WGS84")
    with pytest.raises(ValueError, match="UTM zone not specified in input CRS"):
        utm_converter_no_zone.to_crs(CoordinateConverter.WGS84)
    with pytest.raises(ValueError, match="not supported"):
        wgs_converter.to_crs("EPSG:3857")


def test_get_wgs84_from_wgs(wgs_converter):
    lon, lat = wgs_converter.get_wgs84()
    assert lon == wgs_converter.x
    assert lat == wgs_converter.y
    assert wgs_converter._wgs_cache == (wgs_converter.x, wgs_converter.y)
    lon2, lat2 = wgs_converter.get_wgs84()
    assert lon2 == wgs_converter.x
    assert lat2 == wgs_converter.y


def test_get_zone(wgs_converter, utm_converter, wgs_converter_sydney):
    zone, hemi = wgs_converter.get_zone()
    assert zone == UTM_ZONE_EXPECTED
    assert hemi == UTM_HEMI_EXPECTED
    zone_u, hemi_u = utm_converter.get_zone()
    assert zone_u == UTM_ZONE_EXPECTED
    assert hemi_u == UTM_HEMI_EXPECTED
    zone_s, hemi_s = wgs_converter_sydney.get_zone()
    assert zone_s == UTM_ZONE_SYD
    assert hemi_s == UTM_HEMI_SYD


def test_get_utm_crs(wgs_converter, wgs_converter_sydney):
    crs_str, zone, hemi = wgs_converter.get_utm_crs()
    assert zone == UTM_ZONE_EXPECTED
    assert hemi == UTM_HEMI_EXPECTED
    assert f"+zone={UTM_ZONE_EXPECTED}" in crs_str
    assert "+south" not in crs_str
    crs_str_s, zone_s, hemi_s = wgs_converter_sydney.get_utm_crs()
    assert zone_s == UTM_ZONE_SYD
    assert hemi_s == UTM_HEMI_SYD
    assert f"+zone={UTM_ZONE_SYD}" in crs_str_s
    assert "+south" in crs_str_s
    crs_str_f, zone_f, hemi_f = wgs_converter.get_utm_crs(zone=31, hemi="S")
    assert zone_f == 31
    assert hemi_f == "S"
    assert "+zone=31" in crs_str_f
    assert "+south" in crs_str_f


def test_to_utm_from_wgs(wgs_converter, wgs_converter_sydney):
    e, n, zone, hemi = wgs_converter.to_utm()
    assert zone == UTM_ZONE_EXPECTED
    assert hemi == UTM_HEMI_EXPECTED
    assert np.isclose(e, UTM_E_EXPECTED, atol=1)
    assert np.isclose(n, UTM_N_EXPECTED, atol=1)
    e_s, n_s, zone_s, hemi_s = wgs_converter_sydney.to_utm()
    assert zone_s == UTM_ZONE_SYD
    assert hemi_s == UTM_HEMI_SYD
    assert np.isclose(e_s, UTM_E_SYD, atol=1)
    assert np.isclose(n_s, UTM_N_SYD, atol=1)
    e_f, n_f, zone_f, hemi_f = wgs_converter.to_utm(zone=31, hemi="N")
    assert zone_f == 31
    assert hemi_f == "N"
    assert not np.isclose(e_f, UTM_E_EXPECTED, atol=1)


def test_properties(wgs_converter, wgs_converter_sydney):
    assert wgs_converter.utm_zone == UTM_ZONE_EXPECTED
    assert wgs_converter.utm_hemi == UTM_HEMI_EXPECTED
    assert wgs_converter_sydney.utm_zone == UTM_ZONE_SYD
    assert wgs_converter_sydney.utm_hemi == UTM_HEMI_SYD


def test_to_utm_with_different_crs():
    """Test to_utm method with non-WGS84 input CRS"""
    converter = CoordinateConverter(
        [UTM_E_EXPECTED], [UTM_N_EXPECTED], LONDON_UTM_CRS)

    with pytest.raises(ValueError, match="Conversion from"):
        converter.to_utm(zone=33)


def test_to_wgs84_direct_call():
    """Test direct call to to_wgs84 method"""
    # Create converter with WGS84 coordinates
    lat, lon = 55.0, 12.0
    converter = CoordinateConverter.from_latlon(lat, lon)

    lon_result, lat_result = converter.to_wgs84()
    assert np.isclose(lon_result, lon)
    assert np.isclose(lat_result, lat)

    utm_converter = CoordinateConverter(
        UTM_E_EXPECTED,
        UTM_N_EXPECTED,
        LONDON_UTM_CRS,
    )
    lon_utm, lat_utm = utm_converter.to_wgs84()
    assert isinstance(lon_utm, np.float64)
    assert isinstance(lat_utm, np.float64)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--color=yes"])

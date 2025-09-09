from datetime import datetime

import numpy as np
import pandas as pd


def solar_position(dates, lat, lng, temperature=10.0, pressure=101.0):
    """
    Calculate sun position (azimuth, altitude) and 3D vectors with atmospheric refraction correction.
    Based on SunCalc by Vladimir Agafonkin (https://github.com/mourner/suncalc) with added Sæmundsson atmospheric refraction correction.

    Parameters:
    -----------
    dates : datetime, array-like
        Array of dates (can be pandas DatetimeIndex, list of datetime objects, etc.)
    lat : float, array-like
        Latitude(s) in degrees
    lng : float, array-like
        Longitude(s) in degrees
    temperature : float, default=10.0
        Temperature in degrees Celsius for refraction correction
    pressure : float, default=101.0
        Atmospheric pressure in kilopascals for refraction correction

    Returns:
    --------
    sun_vectors : numpy.ndarray
        Array of 3D unit vectors pointing towards the sun
    celestial_coord : numpy.ndarray
        Array of azimuth and altitude angles (in radians)
    """
    PI = np.pi
    rad = PI / 180
    dayMs = 1000 * 60 * 60 * 24
    J1970 = 2440587.5
    J2000 = 2451545.0
    e = rad * 23.4397

    if isinstance(dates, (pd.Timestamp, datetime)):
        dates = pd.DatetimeIndex([dates])
    else:
        dates = pd.to_datetime(dates)

    if dates.tz is None:
        dates = dates.tz_localize("UTC")
    else:
        dates = dates.tz_convert("UTC")

    epoch_start = pd.Timestamp("1970-01-01", tz="UTC")
    delta = dates - epoch_start
    ms = np.array(delta.total_seconds() * 1000.0)
    julian = ms / dayMs + J1970
    days = julian - J2000

    lat_array = np.asarray([lat], dtype=float).flatten()
    lng_array = np.asarray([lng], dtype=float).flatten()

    if lat_array.shape != lng_array.shape:
        raise ValueError(f"Latitude and Longitude inputs must have the same number of elements. "
                         f"Got shapes: {lat_array.shape} and {lng_array.shape}")

    lat_in_range = (lat_array >= -90) & (lat_array <= 90)
    if not np.all(lat_in_range):
        invalid_lats = lat_array[~lat_in_range]  # ~ is logical NOT
        raise ValueError(
            f"Invalid latitude(s) found outside [-90, 90]: {invalid_lats}")

    lng_in_range = (lng_array >= -180) & (lng_array <= 180)
    if not np.all(lng_in_range):
        invalid_lngs = lng_array[~lng_in_range]
        raise ValueError(
            f"Invalid longitude(s) found outside [-180, 180]: {invalid_lngs}")

    days = days[:, np.newaxis]  # Shape (n_dates, 1)
    lat_array = lat_array[np.newaxis, :]  # Shape (1, n_locations)
    lng_array = lng_array[np.newaxis, :]  # Shape (1, n_locations)

    lw = rad * -lng_array
    phi = rad * lat_array

    M = rad * (357.5291 + 0.98560028 * days)

    C = rad * (1.9148 * np.sin(M) + 0.02 *
               np.sin(2 * M) + 0.0003 * np.sin(3 * M))
    P = rad * 102.9372
    L = M + C + P + PI

    dec = np.arcsin(np.sin(e) * np.sin(L))
    ra = np.arctan2(np.sin(L) * np.cos(e), np.cos(L))

    H = rad * (280.16 + 360.9856235 * days) - lw - ra

    alt = np.arcsin(np.sin(phi) * np.sin(dec) +
                    np.cos(phi) * np.cos(dec) * np.cos(H))

    alt_deg = alt / rad
    safe_alt_deg = np.maximum(alt_deg, 0.1)
    refraction_arcmin = 1.02 / np.tan(
        (safe_alt_deg + 10.3 / (safe_alt_deg + 5.11)) * rad
    )

    pressure_correction = pressure / 101.0
    temperature_correction = 283 / (273 + temperature)
    refraction_arcmin *= pressure_correction * temperature_correction

    refraction_rad = refraction_arcmin * (rad / 60.0)
    alt_corrected = alt + refraction_rad

    az = (np.arctan2(np.sin(H), np.cos(H) *
          np.sin(phi) - np.tan(dec) * np.cos(phi)) + np.pi)

    x = np.cos(alt_corrected) * np.sin(az)
    y = np.cos(alt_corrected) * np.cos(az)
    z = np.sin(alt_corrected)

    sun_vectors = np.stack([x.T, y.T, z.T], axis=-1)
    celestial_coord = np.stack([az.T, alt_corrected.T], axis=-1)

    return sun_vectors, celestial_coord


def main():
    if __name__ == "__main__":
        import matplotlib.pyplot as plt

        time_series = pd.date_range(
            "2024-01-01 00:00:00", "2024-01-01 23:59:00", freq="15 min", tz="Europe/Copenhagen"
        )
        solar_vector, celestial_coord = solar_position(time_series, [55], [12])

        celestial_coord *= 180 / np.pi

        fig, axes = plt.subplots(2, 1, figsize=(8, 12))
        axes[0].scatter(time_series, solar_vector.T[0], label="x")
        axes[0].scatter(time_series, solar_vector.T[1], label="y")
        axes[0].scatter(time_series, solar_vector.T[2], label="z")
        axes[1].scatter(time_series, celestial_coord.T[0] % 180, label="az")
        axes[1].scatter(time_series, celestial_coord.T[1], label="alt")
        plt.legend()
        plt.show()


main()

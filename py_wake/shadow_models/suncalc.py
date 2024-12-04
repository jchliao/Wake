from typing import Union, Tuple
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

def solar_position(
    dates: Union[pd.DatetimeIndex, ArrayLike], 
    lat: Union[float, ArrayLike], 
    lng: Union[float, ArrayLike]
) -> Tuple[NDArray, NDArray]:
    """
    Calculate 3D vectors representing the direction of the sun for given dates, latitude, and longitude.
    Based on SunCalc by Vladimir Agafonkin (https://github.com/mourner/suncalc)

    Parameters:
    dates : array-like
        Array of dates (can be pandas DatetimeIndex, list of datetime objects, or similar).
    lat : float or array-like
        Latitude(s) in degrees.
    lng : float or array-like
        Longitude(s) in degrees.

    Returns:
    sun_vectors : numpy.ndarray
        Array of 3D unit vectors pointing towards the sun.
    celestial_coord : numpy.ndarray
        Array of azimuth and altitude angles (in radians).

    Notes:
    - The function handles broadcasting of input arrays internally.
    - All input arrays should be convertible to numpy arrays.
    """

    # Constants
    rad = np.pi / 180  # Degrees to radians conversion factor
    epochStart = pd.Timestamp('1970-01-01')
    J1970 = 2440587.5  # Julian date at epoch start
    J2000 = 2451545.0  # Julian date at J2000.0
    dayMs = 24 * 60 * 60 * 1000  # Milliseconds in one day
    e = rad * 23.4397  # Obliquity of the Earth

    # Convert input to appropriate types
    dates = pd.to_datetime(dates)
    lat = np.array(lat, dtype=float)
    lng = np.array(lng, dtype=float)

    # Convert dates to Julian days
    delta = dates - epochStart  # pandas.TimedeltaIndex
    ms = np.array(delta.total_seconds() * 1000.0)  # Convert to milliseconds
    julian = ms / dayMs + J1970
    days = julian - J2000

    # Reshape arrays to make them broadcastable
    days = days[:, np.newaxis]  # Shape (n_dates, 1)
    lat = lat[np.newaxis, :]    # Shape (1, n_locations)
    lng = lng[np.newaxis, :]    # Shape (1, n_locations)

    # Mean anomaly
    M = rad * (357.5291 + 0.98560028 * days)

    # Equation of the center
    C = rad * (1.9148 * np.sin(M) + 0.0200 * np.sin(2 * M) + 0.0003 * np.sin(3 * M))

    # Ecliptic longitude
    P = rad * 102.9372  # Perihelion of the Earth
    L = M + C + P + np.pi

    # Declination and right ascension
    dec = np.arcsin(np.sin(e) * np.sin(L))
    ra = np.arctan2(np.cos(e) * np.sin(L), np.cos(L))

    # Sidereal time
    lw = rad * -lng  # Local longitude in radians
    phi = rad * lat   # Local latitude in radians
    GMST = rad * (280.16 + 360.9856235 * days)  # Greenwich Mean Sidereal Time
    LST = GMST + lw  # Local Sidereal Time

    # Hour angle
    H = LST - ra

    # Altitude and azimuth
    alt = np.arcsin(np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(H))
    az = np.arctan2(np.sin(H), np.cos(H) * np.sin(phi) - np.tan(dec) * np.cos(phi)) + np.pi

    # Convert azimuth and altitude to 3D vectors
    x = np.cos(alt) * np.sin(az)
    y = np.cos(alt) * np.cos(az)
    z = np.sin(alt)

    sun_vectors = np.stack((x, y, z), axis=-1)
    celestial_coord = np.stack((az, alt), axis=-1)
    return sun_vectors, celestial_coord


    
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    longitudes = [12, 12.5]
    latitudes = [55, 55.5]
    datetime = pd.date_range("2024-06-01 01:00:00", "2024-06-01 23:00:00", freq="min")

    sun_vectors, celestial_coord = solar_position(datetime, latitudes, longitudes)

    fig, ax = plt.subplots(1, 3, figsize = (8,4))
    # ax[0].scatter(*celestial_coord[:,0].T, c = datetime)
    ax[0].scatter(datetime, sun_vectors[:,0, 0])
    ax[1].scatter(datetime, sun_vectors[:,0, 1])
    ax[2].scatter(datetime, sun_vectors[:,0, 2])
    # ax[2].scatter(sun_vectors[:,0,0], sun_vectors[:,0,1], c = sun_vectors[:,0,2])
    plt.show()
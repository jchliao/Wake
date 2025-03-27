import numpy as np
from pyproj import Transformer, CRS

class CoordinateConverter:
    """A class to handle coordinate transformations between different coordinate reference systems."""
    
    # Constants
    WGS84 = "EPSG:4326"  # Standard WGS84 (lat/lon)
    
    def __init__(self, x, y, input_crs):
        """
        Initialize the converter with x, y coordinates and their CRS.
        
        Parameters
        ----------
        x : array-like
            x coordinates (longitude/easting)
        y : array-like
            y coordinates (latitude/northing)
        input_crs : str
            The coordinate reference system of the input coordinates.
            Can be EPSG code (e.g., "EPSG:4326") or proj4 string
        """
        self.x = np.asarray(x)
        self.y = np.asarray(y)
        self.input_crs = input_crs
        self._transformers = {}
        
        # Cache the WGS84 coordinates for faster access
        self._wgs84_coords = None
        
    @classmethod
    def from_latlon(cls, lat, lon):
        """
        Create a converter instance from latitude and longitude coordinates.
        
        Parameters
        ----------
        lat : array-like
            Latitude coordinates
        lon : array-like
            Longitude coordinates
            
        Returns
        -------
        CoordinateConverter
            A new converter instance initialized with WGS84 coordinates
        """
        return cls(lon, lat, cls.WGS84)
    
    def _get_transformer(self, target_crs):
        """Get or create a transformer for the target CRS."""
        key = (self.input_crs, target_crs)
        if key not in self._transformers:
            self._transformers[key] = Transformer.from_crs(
                self.input_crs,
                target_crs,
                always_xy=True
            )
        return self._transformers[key]
    
    def to_crs(self, target_crs):
        """
        Transform coordinates to target CRS.
        
        Parameters
        ----------
        target_crs : str
            The target coordinate reference system.
            Can be EPSG code or proj4 string
            
        Returns
        -------
        x, y : numpy.ndarray
            Transformed coordinates
        """
        transformer = self._get_transformer(target_crs)
        x_new, y_new = transformer.transform(self.x, self.y)
        return x_new, y_new
    
    def get_wgs84_coords(self):
        """
        Get coordinates in WGS84 (EPSG:4326) format.
        
        Returns
        -------
        lon, lat : numpy.ndarray
            Longitude and latitude coordinates
        """
        if self._wgs84_coords is None:
            if self.input_crs == self.WGS84:
                self._wgs84_coords = (self.x, self.y)
            else:
                self._wgs84_coords = self.to_crs(self.WGS84)
        
        return self._wgs84_coords
    
    def get_utm_zone(self):
        """
        Calculate the UTM zone for the coordinates.
        
        Returns
        -------
        zone : int
            UTM zone number
        hemisphere : str
            'N' for northern hemisphere, 'S' for southern hemisphere
        """
        lon, lat = self.get_wgs84_coords()
        mean_lon = np.mean(lon)
        mean_lat = np.mean(lat)
        
        zone = int((mean_lon + 180) / 6) + 1
        hemisphere = 'N' if mean_lat >= 0 else 'S'
        
        return zone, hemisphere
    
    def get_utm_crs(self, zone=None, hemisphere=None):
        """
        Get the UTM CRS string for the coordinates.
        
        Parameters
        ----------
        zone : int, optional
            UTM zone number. If None, automatically calculated.
        hemisphere : str, optional
            'N' for northern hemisphere, 'S' for southern hemisphere.
            If None, automatically determined.
            
        Returns
        -------
        utm_crs : str
            The UTM CRS string
        zone : int
            UTM zone number
        hemisphere : str
            'N' for northern hemisphere, 'S' for southern hemisphere
        """
        if zone is None or hemisphere is None:
            calculated_zone, calculated_hemisphere = self.get_utm_zone()
            zone = zone or calculated_zone
            hemisphere = hemisphere or calculated_hemisphere
            
        # Create UTM CRS string with hemisphere
        south = "+south " if hemisphere == 'S' else ""
        utm_crs = f"+proj=utm +zone={zone} {south}+ellps=WGS84 +datum=WGS84 +units=m +no_defs"
        
        return utm_crs, zone, hemisphere
    
    def to_utm(self, zone=None, hemisphere=None):
        """
        Transform coordinates to UTM.
        Automatically selects the appropriate UTM zone and hemisphere if not specified.
        
        Parameters
        ----------
        zone : int, optional
            UTM zone number. If None, automatically calculated.
        hemisphere : str, optional
            'N' for northern hemisphere, 'S' for southern hemisphere.
            If None, automatically determined.
            
        Returns
        -------
        easting : numpy.ndarray
            UTM easting coordinates
        northing : numpy.ndarray
            UTM northing coordinates
        zone : int
            UTM zone number
        hemisphere : str
            'N' for northern hemisphere, 'S' for southern hemisphere
        """
        utm_crs, zone, hemisphere = self.get_utm_crs(zone, hemisphere)
        easting, northing = self.to_crs(utm_crs)
        
        return easting, northing, zone, hemisphere
    
    def to_wgs84(self):
        """
        Transform coordinates to WGS84 (EPSG:4326).
        
        Returns
        -------
        lon, lat : numpy.ndarray
            Longitude and latitude coordinates
        """
        return self.get_wgs84_coords()
    
    @property
    def utm_zone(self):
        """
        Get the UTM zone number for the coordinates.
        
        Returns
        -------
        zone : int
            UTM zone number
        """
        zone, _ = self.get_utm_zone()
        return zone
    
    @property
    def utm_hemisphere(self):
        """
        Get the UTM hemisphere for the coordinates.
        
        Returns
        -------
        hemisphere : str
            'N' for northern hemisphere, 'S' for southern hemisphere
        """
        _, hemisphere = self.get_utm_zone()
        return hemisphere

import numpy as np
from pyproj import Transformer

class CoordinateConverter:
    """A class to handle coordinate transformations between different coordinate reference systems."""
    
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
    
    def to_utm(self):
        """
        Transform coordinates to UTM.
        Automatically selects the appropriate UTM zone.
        
        Returns
        -------
        x, y : numpy.ndarray
            UTM coordinates (easting, northing)
        zone : int
            UTM zone number
        """
        # First convert to WGS84 if not already
        if self.input_crs != "EPSG:4326":
            lon, lat = self.to_crs("EPSG:4326")
        else:
            lon, lat = self.x, self.y
            
        # Calculate UTM zone based on mean longitude
        zone = int((np.mean(lon) + 180) / 6) + 1
        
        # Create UTM CRS string
        utm_crs = f"+proj=utm +zone={zone} +ellps=WGS84"
        
        # Transform to UTM
        easting, northing = self.to_crs(utm_crs)
        return easting, northing, zone
    
    def to_wgs84(self):
        """
        Transform coordinates to WGS84 (EPSG:4326).
        
        Returns
        -------
        lon, lat : numpy.ndarray
            Longitude and latitude coordinates
        """
        return self.to_crs("EPSG:4326")


if __name__ == "__main__":
    x = [12.10, 12.20]  # longitude
    y = [55.69, 55.49]  # latitude
    converter = CoordinateConverter(x, y, "EPSG:4326")
    easting, northing, zone = converter.to_utm()
    print(f"UTM coordinates (zone {zone}):")
    print(f"Easting: {easting}")
    print(f"Northing: {northing}")
    
    converter = CoordinateConverter(easting, northing, f"+proj=utm +zone={zone} +ellps=WGS84")
    x_new, y_new = converter.to_wgs84()
    print("\nWGS84 coordinates:")
    print(f"X: {x_new}")
    print(f"Y: {y_new}")

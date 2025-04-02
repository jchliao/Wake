import numpy as np

class CoordinateConverter:
    """A class to handle coordinate transformations between different coordinate reference systems. Based on github.com/Turbo87/utm/"""
    WGS84 = "EPSG:4326"
    
    K0 = 0.9996
    R = 6378137
    
    E = 0.00669438
    E2 = E * E
    E3 = E2 * E
    E_P2 = E / (1 - E)
    
    SQRT_E = np.sqrt(1 - E)
    _E = (1 - SQRT_E) / (1 + SQRT_E)
    _E2 = _E * _E
    _E3 = _E2 * _E
    _E4 = _E3 * _E
    _E5 = _E4 * _E
    
    M1 = (1 - E / 4 - 3 * E2 / 64 - 5 * E3 / 256)
    M2 = (3 * E / 8 + 3 * E2 / 32 + 45 * E3 / 1024)
    M3 = (15 * E2 / 256 + 45 * E3 / 1024)
    M4 = (35 * E3 / 3072)
    
    P2 = (3 / 2 * _E - 27 / 32 * _E3 + 269 / 512 * _E5)
    P3 = (21 / 16 * _E2 - 55 / 32 * _E4)
    P4 = (151 / 96 * _E3 - 417 / 128 * _E5)
    P5 = (1097 / 512 * _E4)
    
    ZONE_LETTERS = "CDEFGHJKLMNPQRSTUVWXX"
    
    def __init__(self, x, y, crs):
        self.x = np.asarray(x)
        self.y = np.asarray(y)
        self.crs = crs
        self._wgs_cache = None
    
    @classmethod
    def from_latlon(cls, lat, lon):
        cls._check_latlon(lat, lon)
        return cls(lon, lat, cls.WGS84)
    
    @staticmethod
    def _check_latlon(lat, lon):
        lat = np.asarray(lat)
        lon = np.asarray(lon)
        
        if np.any((lat < -80) | (lat > 84)):
            raise ValueError('latitude out of range (must be between 80 deg S and 84 deg N)')
        if np.any((lon < -180) | (lon > 180)):
            raise ValueError('longitude out of range (must be between 180 deg W and 180 deg E)')
    
    @staticmethod
    def _check_utm(e, n, strict=True):
        if strict:
            e = np.asarray(e)
            n = np.asarray(n)
            
            if np.any((e < 100000) | (e >= 1000000)):
                raise ValueError('easting out of range (must be between 100,000 m and 999,999 m)')
            if np.any((n < 0) | (n > 10000000)):
                raise ValueError('northing out of range (must be between 0 m and 10,000,000 m)')
    
    @staticmethod
    def _check_zone(zn, zl=None):
        if not 1 <= zn <= 60:
            raise ValueError('zone number out of range (must be between 1 and 60)')
            
        if zl and zl not in 'CDEFGHJKLMNPQRSTUVWX':
            raise ValueError('zone letter out of range (must be between C and X)')
    
    @staticmethod
    def zone_to_lon(zone):
        return (zone - 1) * 6 - 180 + 3
    
    @staticmethod
    def _norm_angle(angle):
        return (angle + np.pi) % (2 * np.pi) - np.pi
    
    @staticmethod
    def _has_mixed_signs(arr):
        arr = np.asarray(arr)
        return np.min(arr) < 0 and np.max(arr) >= 0
    
    @staticmethod
    def get_zone_num(lat, lon):
        if hasattr(lat, '__len__') and len(lat) > 1:
            mlat = np.mean(lat)
            mlon = np.mean(lon)
        else:
            mlat = lat
            mlon = lon
            
        # Special case for Norway
        if 56 <= mlat < 64 and 3 <= mlon < 12:
            return 32
            
        # Special cases for Svalbard
        if 72 <= mlat < 84:
            if 0 <= mlon < 9:
                return 31
            elif 9 <= mlon < 21:
                return 33
            elif 21 <= mlon < 33:
                return 35
            elif 33 <= mlon < 42:
                return 37
        
        return ((mlon + 180) / 6).astype(int) + 1
    
    @staticmethod
    def get_zone_letter(lat):
        if hasattr(lat, '__len__') and len(lat) > 0:
            lat = lat.flat[0]
            
        if -80 <= lat <= 84:
            return CoordinateConverter.ZONE_LETTERS[int(lat + 80) >> 3]
        else:
            return None
    
    def to_crs(self, target):
        if self.crs == self.WGS84 and "utm" in target.lower():
            parts = target.split()
            zone = None
            is_s = False
            
            for part in parts:
                if "+zone=" in part:
                    zone = int(part.split("=")[1])
                if "+south" in part:
                    is_s = True
            
            if zone is None:
                raise ValueError("UTM zone not specified in target CRS")
            
            is_n = not is_s
            e, n, _, _ = self._ll_to_utm(self.y, self.x, zone, is_n)
            return e, n
        
        elif "utm" in self.crs.lower() and target == self.WGS84:
            parts = self.crs.split()
            zone = None
            is_s = False
            
            for part in parts:
                if "+zone=" in part:
                    zone = int(part.split("=")[1])
                if "+south" in part:
                    is_s = True
            
            if zone is None:
                raise ValueError("UTM zone not specified in input CRS")
            
            is_n = not is_s
            lat, lon = self._utm_to_ll(self.x, self.y, zone, northern=is_n)
            return lon, lat
        
        elif self.crs == target:
            return self.x, self.y
            
        else:
            raise ValueError(f"Conversion from {self.crs} to {target} not supported")
    
    def _ll_to_utm(self, lat, lon, force_zone=None, force_n=None, force_zl=None):
        self._check_latlon(lat, lon)
        
        if force_zl and force_n is not None:
            raise ValueError('set either force_zl or force_n, but not both')
            
        lat = np.asarray(lat)
        lon = np.asarray(lon)
            
        lat_rad = np.radians(lat)
        sin_lat = np.sin(lat_rad)
        cos_lat = np.cos(lat_rad)
        
        tan_lat = sin_lat / cos_lat
        tan_lat2 = tan_lat * tan_lat
        tan_lat4 = tan_lat2 * tan_lat2
        
        if force_zone is None:
            zone = self.get_zone_num(lat, lon)
        else:
            zone = force_zone
            if force_zl:
                self._check_zone(zone, force_zl)
        
        if force_zl is None and force_n is None:
            zl = self.get_zone_letter(lat)
        else:
            zl = force_zl
            
        if force_n is None:
            is_n = (zl >= 'N')
        else:
            is_n = force_n
        
        clon = self.zone_to_lon(zone)
        clon_rad = np.radians(clon)
        
        check_signs = force_n is None and force_zl is None
        if check_signs and self._has_mixed_signs(lat):
            raise ValueError("latitudes must all have the same sign")
            
        n_val = self.R / np.sqrt(1 - self.E * sin_lat**2)
        c = self.E_P2 * cos_lat**2
        
        a = cos_lat * self._norm_angle(np.radians(lon) - clon_rad)
        a2 = a * a
        a3 = a2 * a
        a4 = a3 * a
        a5 = a4 * a
        a6 = a5 * a
        
        m = self.R * (self.M1 * lat_rad -
                    self.M2 * np.sin(2 * lat_rad) +
                    self.M3 * np.sin(4 * lat_rad) -
                    self.M4 * np.sin(6 * lat_rad))
        
        e = self.K0 * n_val * (a +
                           a3 / 6 * (1 - tan_lat2 + c) +
                           a5 / 120 * (5 - 18 * tan_lat2 + tan_lat4 + 72 * c - 58 * self.E_P2)) + 500000
        
        n = self.K0 * (m + n_val * tan_lat * (a2 / 2 +
                                           a4 / 24 * (5 - tan_lat2 + 9 * c + 4 * c**2) +
                                           a6 / 720 * (61 - 58 * tan_lat2 + tan_lat4 + 600 * c - 330 * self.E_P2)))
        
        if not is_n:
            n += 10000000
            
        return e, n, zone, zl
        
    def _utm_to_ll(self, e, n, zone, zl=None, northern=None, strict=True):
        if strict:
            self._check_utm(e, n)
            self._check_zone(zone, zl)
            
        if not zl and northern is None:
            raise ValueError('either zl or northern needs to be set')
        elif zl and northern is not None:
            raise ValueError('set either zl or northern, but not both')
            
        e = np.asarray(e)
        n = np.asarray(n)
        
        if zl:
            zl = zl.upper()
            is_n = (zl >= 'N')
        else:
            is_n = northern
            
        x = e - 500000
        y = n if is_n else n - 10000000
        
        m = y / self.K0
        mu = m / (self.R * self.M1)
        
        p_rad = (mu +
                self.P2 * np.sin(2 * mu) +
                self.P3 * np.sin(4 * mu) +
                self.P4 * np.sin(6 * mu) +
                self.P5 * np.sin(8 * mu))
        
        p_sin = np.sin(p_rad)
        p_sin2 = p_sin * p_sin
        
        p_cos = np.cos(p_rad)
        
        p_tan = p_sin / p_cos
        p_tan2 = p_tan * p_tan
        p_tan4 = p_tan2 * p_tan2
        
        ep_sin = 1 - self.E * p_sin2
        ep_sin_sqrt = np.sqrt(1 - self.E * p_sin2)
        
        n_val = self.R / ep_sin_sqrt
        r = (1 - self.E) / ep_sin
        
        c = self.E_P2 * p_cos**2
        c2 = c * c
        
        d = x / (n_val * self.K0)
        d2 = d * d
        d3 = d2 * d
        d4 = d3 * d
        d5 = d4 * d
        d6 = d5 * d
        
        lat = p_rad - (p_tan / r) * (
                    d2 / 2 -
                    d4 / 24 * (5 + 3 * p_tan2 + 10 * c - 4 * c2 - 9 * self.E_P2) +
                    d6 / 720 * (61 + 90 * p_tan2 + 298 * c + 45 * p_tan4 - 252 * self.E_P2 - 3 * c2))
        
        lon = (d -
              d3 / 6 * (1 + 2 * p_tan2 + c) +
              d5 / 120 * (5 - 2 * c + 28 * p_tan2 - 3 * c2 + 8 * self.E_P2 + 24 * p_tan4)) / p_cos
        
        clon = self.zone_to_lon(zone)
        lon = self._norm_angle(lon + np.radians(clon))
        
        return np.degrees(lat), np.degrees(lon)
    
    def get_wgs84(self):
        if self._wgs_cache is None:
            if self.crs == self.WGS84:
                self._wgs_cache = (self.x, self.y)
            else:
                self._wgs_cache = self.to_crs(self.WGS84)
        
        return self._wgs_cache
    
    def get_zone(self):
        lon, lat = self.get_wgs84()
        zone = self.get_zone_num(lat, lon)
        zl = self.get_zone_letter(lat)
        hemi = 'N' if zl >= 'N' else 'S'
        
        return zone, hemi
    
    def get_utm_crs(self, zone=None, hemi=None):
        if zone is None or hemi is None:
            calc_zone, calc_hemi = self.get_zone()
            zone = zone or calc_zone
            hemi = hemi or calc_hemi
            
        south = "+south " if hemi == 'S' else ""
        utm_crs = f"+proj=utm +zone={zone} {south}+ellps=WGS84 +datum=WGS84 +units=m +no_defs"
        
        return utm_crs, zone, hemi
    
    def to_utm(self, zone=None, hemi=None):
        if self.crs == self.WGS84:
            is_n = None if hemi is None else (hemi == 'N')
            e, n, zone_num, zl = self._ll_to_utm(
                self.y, self.x, force_zone=zone, force_n=is_n
            )
            
            if hemi is None:
                hemi = 'N' if zl >= 'N' else 'S'
                
            return e, n, zone_num, hemi
        else:
            utm_crs, zone, hemi = self.get_utm_crs(zone, hemi)
            e, n = self.to_crs(utm_crs)
            
            return e, n, zone, hemi
    
    def to_wgs84(self):
        return self.get_wgs84()
    
    @property
    def utm_zone(self):
        zone, _ = self.get_zone()
        return zone
    
    @property
    def utm_hemi(self):
        _, hemi = self.get_zone()
        return hemi

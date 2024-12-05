from datetime import datetime, timezone
from typing import Callable, Tuple, Union

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LogNorm
from numba import jit, prange
from numpy import bool_, float64
from suncalc import solar_position
from tqdm import tqdm
from utm_converter import CoordinateConverter

class ShadowModel:
    def __init__(self, src_x, src_y, src_h, src_crs,
                 turbine_diameter, tower_diameter, solidityFunction, time, wind_direction,
                 elevation_function=lambda x, y: np.zeros(np.shape(x))):
        self.elevation_function = elevation_function
        self.src_x, self.src_y = src_x, src_y
        self.src_crs = src_crs
        self.src_converter = CoordinateConverter(self.src_x, self.src_y, self.src_crs)
        self.turbine_diameter = np.zeros_like(src_x) + turbine_diameter
        self.tower_diameter = np.zeros_like(src_x) + tower_diameter
        self.solidityFunction = solidityFunction
        self.src_h = np.zeros_like(src_x) + src_h
        self.time = time
        self.wind_direction = wind_direction
        self.wind_direction_vector =  np.column_stack((np.cos(np.radians(self.wind_direction)), np.sin(np.radians(self.wind_direction)), np.zeros_like(self.wind_direction)))
        self.src_z = elevation_function(src_x, src_y) + self.src_h
        
        if np.any(self.src_h < self.tower_diameter/2):
            raise ValueError("Rotor hub height cannot be less than half the rotor diameter!")
        
        self.n_src = len(src_x)
    
    @staticmethod
    @jit(nopython=True, parallel=True)
    def _calculate_rotor_shadow_batch(lines_3d, wind_dir_batch, sun_vectors_batch, src_D):
        n_sources, n_receivers, _ = lines_3d.shape
        n_times = len(sun_vectors_batch)
        result = np.zeros((n_receivers, n_times), dtype=np.float32)
        
        # Pre-calculate squared radii once
        radii_squared = (src_D / 2.0) ** 2
        
        for i in prange(n_receivers):
            for j in range(n_times):
                for k in range(n_sources):
                    if sun_vectors_batch[j,k,2] <= 0: # Early exit for night time
                        break
                    
                    # Calculate denominator
                    denom = (wind_dir_batch[j,0] * sun_vectors_batch[j,k,0] + 
                            wind_dir_batch[j,1] * sun_vectors_batch[j,k,1] + 
                            wind_dir_batch[j,2] * sun_vectors_batch[j,k,2])
                    
                    if abs(denom) < 1e-10:
                        continue
                    
                    # Calculate si
                    si = -(lines_3d[k,i,0] * wind_dir_batch[j,0] + 
                        lines_3d[k,i,1] * wind_dir_batch[j,1] + 
                        lines_3d[k,i,2] * wind_dir_batch[j,2]) / denom
                    
                    if si >= 0:
                        continue
                    
                    # Calculate distance squared directly
                    x = lines_3d[k,i,0] + si * sun_vectors_batch[j,k,0]
                    y = lines_3d[k,i,1] + si * sun_vectors_batch[j,k,1]
                    z = lines_3d[k,i,2] + si * sun_vectors_batch[j,k,2]
                    dist_squared = x*x + y*y + z*z
                    
                    if dist_squared <= radii_squared[k]:
                        result[i,j] = 1.0
                        break
                        
        return result

    @staticmethod
    @jit(nopython=True, parallel=True)
    def _calculate_tower_shadow_batch(lines_3d, sun_vectors_batch, tower_diameter):
        tower_radius = tower_diameter/2
        n_sources, n_receivers, _ = lines_3d.shape
        n_times = len(sun_vectors_batch)
        result = np.zeros((n_receivers, n_times), dtype=np.bool_)
        
        # Pre-allocate temporary arrays for each thread
        sun_perp_x = np.zeros(n_sources)
        sun_perp_y = np.zeros(n_sources)
        sun_xy_norms = np.zeros(n_sources)
        sun_elevations = np.zeros(n_sources)
        
        for j in prange(n_receivers):
            # Local copies for each thread
            local_sun_perp_x = sun_perp_x.copy()
            local_sun_perp_y = sun_perp_y.copy()
            local_sun_xy_norms = sun_xy_norms.copy()
            local_sun_elevations = sun_elevations.copy()
            
            for k in range(n_times):
                # Calculate sun-related values inline for current timestep
                for i in range(n_sources):
                    # Perpendicular vector components
                    local_sun_perp_x[i] = -sun_vectors_batch[k,i,1]
                    local_sun_perp_y[i] = sun_vectors_batch[k,i,0]
                    
                    # Normalize perpendicular vector
                    norm = np.sqrt(local_sun_perp_x[i]**2 + local_sun_perp_y[i]**2)
                    if norm > 0:
                        local_sun_perp_x[i] /= norm
                        local_sun_perp_y[i] /= norm
                    
                    # Calculate sun elevation
                    local_sun_xy_norms[i] = np.sqrt(
                        sun_vectors_batch[k,i,0]**2 + 
                        sun_vectors_batch[k,i,1]**2
                    )
                    if local_sun_xy_norms[i] > 0:
                        local_sun_elevations[i] = sun_vectors_batch[k,i,2] / local_sun_xy_norms[i]
                    else:
                        local_sun_elevations[i] = 0.0

                # Shadow calculation loop
                for i in range(n_sources):
                    sun_elev = local_sun_elevations[i]
                    if sun_elev <= 0:
                        break
                    
                    # Inline calculations for better performance
                    perp_dist = (sun_vectors_batch[k,i,0] * lines_3d[i,j,0] + 
                            sun_vectors_batch[k,i,1] * lines_3d[i,j,1])
                    
                    if perp_dist < 0:
                        continue
                    
                    parallel_dist = abs(
                        local_sun_perp_x[i] * lines_3d[i,j,0] + 
                        local_sun_perp_y[i] * lines_3d[i,j,1]
                    )
                    
                    if parallel_dist > tower_radius[i]:
                        continue
                    
                    # Inline elevation calculation
                    lines_xy_norm = np.sqrt(lines_3d[i,j,0]**2 + lines_3d[i,j,1]**2)
                    if lines_xy_norm > 0:
                        lines_elev = lines_3d[i,j,2] / lines_xy_norm
                        if sun_elev <= lines_elev:
                            result[j,k] = True
                            break
                    elif lines_3d[i,j,2] > 0:  # Vertical line case
                        result[j,k] = True
                        break
                    
        return result

    def shadow_tracing(self, rec_x, rec_y, rec_z, wind_dir, sun_vectors, 
                      mode, batch_size=1000):
        original_shape = rec_x.shape
        rec_x, rec_y, rec_z = map(np.ravel, (rec_x, rec_y, rec_z))
        
        n_times = len(sun_vectors)
        n_batches = (n_times + batch_size - 1) // batch_size
        
        src_x, src_y, zone = self.src_converter.to_utm()
        src_coords = np.column_stack((src_x, src_y, self.src_z))[:, np.newaxis, :]
        rec_coords = np.column_stack((rec_x, rec_y, rec_z))[np.newaxis, :, :]
        lines_3d = src_coords - rec_coords
        
        rotor_shadow = np.zeros((len(rec_x), n_times), dtype=np.bool_)
        tower_shadow = np.zeros((len(rec_x), n_times), dtype=np.bool_)

        with tqdm(total=n_batches, desc="Processing time steps") as pbar:
            for batch_start in range(0, n_times, batch_size):
                batch_end = min(batch_start + batch_size, n_times)
                
                if mode.lower() == "rotor":
                    rotor_shadow_batch = self._calculate_rotor_shadow_batch(
                        lines_3d,
                        wind_dir[batch_start:batch_end],
                        sun_vectors[batch_start:batch_end],
                        self.turbine_diameter
                        )
                    tower_shadow_batch = 0
                
                elif mode.lower() == "tower":
                    tower_shadow_batch = self._calculate_tower_shadow_batch(
                        lines_3d,
                        sun_vectors[batch_start:batch_end],
                        self.tower_diameter
                    )
                    rotor_shadow_batch = 0
                    
                    
                elif mode.lower() == "both":
                    rotor_shadow_batch = self._calculate_rotor_shadow_batch(
                        lines_3d,
                        wind_dir[batch_start:batch_end],
                        sun_vectors[batch_start:batch_end],
                        self.turbine_diameter
                        )
                    
                    tower_shadow_batch = self._calculate_tower_shadow_batch(
                        lines_3d,
                        sun_vectors[batch_start:batch_end],
                        self.tower_diameter
                    )

                rotor_shadow[:, batch_start:batch_end] = rotor_shadow_batch
                tower_shadow[:, batch_start:batch_end] = tower_shadow_batch
                pbar.update(1)
        
        return rotor_shadow.reshape(*original_shape, -1), tower_shadow.reshape(*original_shape, -1)
    


    
    def __call__(self, rec_x, rec_y, rec_h, rec_crs, mode : str):
        rec_x = np.atleast_1d(rec_x)
        rec_y = np.atleast_1d(rec_y)
        rec_h = np.ones_like(rec_x)*rec_h
        rec_z = self.elevation_function(rec_x, rec_y) + rec_h
        rec_converter = CoordinateConverter(rec_x, rec_y, rec_crs)

        longitude, latitude = self.src_converter.to_wgs84()
        sun_vectors, celestial_coord = solar_position(self.time, latitude, longitude)

        # sun_filter = sun_vectors[:,:,-1] > 0 # check if z angle is above 0
        # sun_vectors_masked = sun_vectors[sun_filter, :] # [time, src, 3]
        # sun_vectors_masked = np.ma.masked_array(sun_vectors, mask=~sun_filter[...,v np.newaxis])
        # time_masked = self.time[sun_filter]
        # wind_direction_masked = self.wind_direction[sun_filter]
        
        rec_x, rec_y, zone = rec_converter.to_utm()
        
        rotor_shadow, tower_shadow = self.shadow_tracing(rec_x, rec_y, rec_z, self.wind_direction_vector, sun_vectors, mode)
        return rotor_shadow, tower_shadow
    
    
if __name__ == "__main__":
    import os
    import sys
    CUR_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJ_DIR = os.path.dirname(os.path.dirname(CUR_DIR))
    sys.path.append(PROJ_DIR)
    
    import numpy as np
    import xarray as xr
    from numpy import newaxis as na

    from py_wake.deficit_models.gaussian import BastankhahGaussian
    from py_wake.literature.gaussian_models import Bastankhah_PorteAgel_2014
    from py_wake.examples.data import example_data_path
    from py_wake.site import XRSite
    from py_wake.wind_turbines import WindTurbine
    from py_wake.site.shear import PowerShear
    from py_wake.utils.layouts import rectangle
    from py_wake.wind_turbines.power_ct_functions import CubePowerSimpleCt
    from py_wake.examples.data.hornsrev1 import V80
    from scipy.interpolate import interp1d
    from py_wake.flow_map import XYGrid

    d = np.load(example_data_path + "/time_series.npz")
    n_days=30
    wd, ws, ws_std = [d[k][:6*24*n_days] for k in ['wd', 'ws', 'ws_std']]
    ti = np.minimum(ws_std/ws,.5)
    time_stamp = pd.date_range("2024-01-01 12:00:00", "2024-02-01 12:00:00", freq="min")
    ws = np.ones(len(time_stamp))*10
    wd = np.random.uniform(0, 360, len(time_stamp))*100
    # wt = V80()
    wt = WindTurbine(name="test",
                        diameter=80,
                        hub_height=70,
                        powerCtFunction=CubePowerSimpleCt(ws_cutin=3, ws_cutout=25, ws_rated=12,
                                                            power_rated=2000, power_unit='kW',
                                                            ct=8 / 9, additional_models=[]),
                        tower_diameter=np.array([50]),
                        solidityFunction=interp1d([0, 40], [1, 1], kind = 'linear')
                        )
    # x, y = [0, 100], [0, -100]
    x, y = [12, 12.02], [55, 55.02]
    
    f = [0.036, 0.039, 0.052, 0.07, 0.084, 0.064, 0.086, 0.118, 0.152, 0.147, 0.1, 0.052]
    A = [9.177, 9.782, 9.532, 9.91, 10.043, 9.594, 9.584, 10.515, 11.399, 11.687, 11.637, 10.088]
    k = [2.393, 2.447, 2.412, 2.592, 2.756, 2.596, 2.584, 2.549, 2.471, 2.607, 2.627, 2.326]
    wds = np.linspace(0, 360, len(f), endpoint=False)
    ti = .1

    site = XRSite(
        ds=xr.Dataset(data_vars={'WS': 10, 'P': ('wd', f), 'TI': ti},
                    coords={'wd': wds}))
    
    wf_model = Bastankhah_PorteAgel_2014(site, wt, k=0.0324555)
    sim_res_time = wf_model(x, y, # wind turbine positions
                            wd=wd, # Wind direction time series
                            ws=ws, # Wind speed time series
                            time=time_stamp, # time stamps
                            TI=ti, # turbulence intensity time series
                    )
    # src_crs = f"+proj=utm +zone={33} +ellps=WGS84"
    src_crs = "EPSG:4326"
    sm = sim_res_time.shadow_model(src_crs)
    
    # rec_crs = f"+proj=utm +zone={33} +ellps=WGS84"
    rec_crs = "EPSG:4326"
    mode = "both"
    # xx = np.linspace(-2000, 2000, 10)
    # yy = np.linspace(-2000, 2000, 10)
    xx = np.linspace(11.99, 12.03, 100)
    yy = np.linspace(54.99, 55.03, 100)
    
    rec_x, rec_y = np.meshgrid(xx, yy)
    
    # rotor_shadow, tower_shadow = sm(rec_x=rec_x, rec_y=rec_y, rec_h=0, rec_crs=rec_crs, mode=mode)

    # fig, ax = plt.subplots()
    # cf = ax.contourf(xx, yy, np.sum(rotor_shadow,axis=-1), cmap = "jet", norm = LogNorm())
    # plt.colorbar(cf, ax = ax)
    # ax.scatter(x, y, color = "k")
    # plt.show()

    fig, axes = plt.subplots(1,2, figsize = (8,3))
    smap = sim_res_time.shadow_map(src_crs, rec_crs, mode, grid=XYGrid(x=np.linspace(11.99, 12.03, 100), y=np.linspace(54.99, 55.03, 100), h=0))
    smap['Rotor shadow'].isel(time=0).squeeze().plot(ax=axes[0])
    smap['Tower shadow'].isel(time=0).squeeze().plot(ax=axes[1])
    for ax in axes:
        ax.scatter(x, y, color = "k")
    plt.show()
    print(smap['Rotor shadow'])
    
    sim_res_time.animate_shadow(src_crs, rec_crs, "rotor", 
                    grid=XYGrid(x=np.linspace(11.99, 12.03, 100), 
                               y=np.linspace(54.99, 55.03, 100), 
                               h=0))
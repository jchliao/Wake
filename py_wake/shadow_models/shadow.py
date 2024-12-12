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
    @jit(nopython = True, parallel=True)
    def _calculate_rotor_shadow_batch(lines_3d, wind_dir_batch, sun_vectors_batch, src_D):
        n_sources, n_receivers, _ = lines_3d.shape
        n_times = sun_vectors_batch.shape[0]
        result = np.zeros((n_receivers, n_times), dtype=np.float32)
        radii_squared = (src_D / 2.0) ** 2

        for t in prange(n_times):
            wind_dir = wind_dir_batch[t]
            for i in range(n_receivers):
                for k in range(n_sources):
                    sun_vector = sun_vectors_batch[t, k]
                    if sun_vector[2] <= 0:
                        continue

                    denom = (wind_dir[0] * sun_vector[0] +
                            wind_dir[1] * sun_vector[1] +
                            wind_dir[2] * sun_vector[2])

                    if abs(denom) < 1e-10:
                        continue

                    line = lines_3d[k, i]
                    numerator = (line[0] * wind_dir[0] +
                                line[1] * wind_dir[1] +
                                line[2] * wind_dir[2])
                    si = -numerator / denom

                    if si >= 0:
                        continue

                    x = line[0] + si * sun_vector[0]
                    y = line[1] + si * sun_vector[1]
                    z = line[2] + si * sun_vector[2]
                    dist_squared = x * x + y * y + z * z

                    if dist_squared <= radii_squared[k]:
                        result[i, t] = 1.0
                        break

        return result

    @staticmethod
    @jit(nopython=True, parallel=True)
    def _calculate_tower_shadow_batch(lines_3d, sun_vectors_batch, tower_diameter):
        tower_radius = tower_diameter / 2
        n_sources, n_receivers, _ = lines_3d.shape
        n_times = sun_vectors_batch.shape[0]
        result = np.zeros((n_receivers, n_times), dtype=np.bool_)

        for j in prange(n_receivers):
            for k in range(n_times):
                for i in range(n_sources):
                    sun_vector = sun_vectors_batch[k, i]
                    sun_x, sun_y, sun_z = sun_vector

                    sun_perp_x = -sun_y
                    sun_perp_y = sun_x
                    norm = np.hypot(sun_perp_x, sun_perp_y)
                    if norm > 0:
                        sun_perp_x /= norm
                        sun_perp_y /= norm

                    sun_xy_norm = np.hypot(sun_x, sun_y)
                    sun_elev = sun_z / sun_xy_norm if sun_xy_norm > 0 else 0.0

                    if sun_elev <= 0:
                        break

                    line = lines_3d[i, j]
                    line_x, line_y, line_z = line

                    perp_dist = sun_x * line_x + sun_y * line_y
                    if perp_dist < 0:
                        continue

                    parallel_dist = abs(sun_perp_x * line_x + sun_perp_y * line_y)
                    if parallel_dist > tower_radius[i]:
                        continue

                    line_xy_norm = np.hypot(line_x, line_y)
                    if line_xy_norm > 0:
                        line_elev = line_z / line_xy_norm
                        if sun_elev <= line_elev:
                            result[j, k] = True
                            break
                    elif line_z > 0:
                        result[j, k] = True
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
                    
                elif mode.lower() == "test":
                    rotor_shadow_batch = self._calculate_rotor_shadow_batch(
                        lines_3d,
                        wind_dir[batch_start:batch_end],
                        sun_vectors[batch_start:batch_end],
                        self.turbine_diameter
                        )
                    
                    tower_shadow_batch = self._calculate_rotor_shadow_batch2(
                        lines_3d,
                        wind_dir[batch_start:batch_end],
                        sun_vectors[batch_start:batch_end],
                        self.turbine_diameter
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
    time_stamp = pd.date_range("2024-01-01 12:00:00", "2025-01-01 17:00:00", freq="min")
    ws = np.ones(len(time_stamp))*10
    wd = np.random.uniform(90, 90, len(time_stamp))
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

    # fig, axes = plt.subplots(1,2, figsize = (8,3))
    # smap = sim_res_time.shadow_map(src_crs, rec_crs, mode, grid=XYGrid(x=np.linspace(11.99, 12.03, 100), y=np.linspace(54.99, 55.03, 100), h=0))
    # smap['Rotor shadow'].isel(time=1).squeeze().plot(ax=axes[0])
    # smap['Tower shadow'].isel(time=1).squeeze().plot(ax=axes[1])
    # for ax in axes:
    #     ax.scatter(x, y, color = "k")
    # plt.show()
    # print(smap['Rotor shadow'])
    
    # sim_res_time.animate_shadow(src_crs, rec_crs, "both", 
    #                 grid=XYGrid(x=np.linspace(11.99, 12.03, 1000), 
    #                            y=np.linspace(54.99, 55.03, 1000), 
    #                            h=0))
    
    rec_x, rec_y = [11.995, 12.025], [55.003, 55.024]
    mode = "both"
    sim_res_time.shadow_calendar(rec_x, rec_y, mode="both")
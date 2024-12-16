from datetime import datetime, timezone
from typing import Callable, Tuple, Union

import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap, LogNorm, to_rgba
from numba import jit, prange
from numpy import bool_, float64
from suncalc import solar_position
from tqdm import tqdm
from utm_converter import CoordinateConverter
import time
from py_wake.flow_map import Grid, HorizontalGrid
import xarray as xr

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
        
        time_diffs = np.diff(time)
        if not np.all(time_diffs == time_diffs[0]): # All samples are consistent
            raise ValueError("Inconsistent sampling rate detected in time series")
        
        self.freq = 3600/time_diffs[0].astype('timedelta64[s]').astype(float) # sample_per_hour
        self.wind_direction = wind_direction
        self.wind_direction_vector =  np.column_stack((np.cos(np.radians(self.wind_direction)), np.sin(np.radians(self.wind_direction)), np.zeros_like(self.wind_direction)))
        self.src_z = elevation_function(src_x, src_y) + self.src_h
        
        if np.any(self.src_h < self.tower_diameter/2):
            raise ValueError("Rotor hub height cannot be less than half the rotor diameter!")
        
        self.n_src = len(src_x)
    
    @staticmethod
    def _calculate_rotor_shadow_batch(lines_3d, batch_wind_dir, batch_sun_vectors, src_D):
        denom = np.einsum('kl, ikl -> ik', batch_wind_dir, batch_sun_vectors)
        epsilon = 1e-8
        denom = np.where(denom == 0, epsilon, denom)
        si = -np.einsum('ijl, kl -> ijk', lines_3d, batch_wind_dir) / denom[:, np.newaxis, :]
        Psi_minus_center = lines_3d[:, :, np.newaxis, :] + si[..., np.newaxis] * batch_sun_vectors[:, np.newaxis, :, :]
        squared_distances = np.sum(Psi_minus_center ** 2, axis=-1)
        radius_squared = (src_D[:, np.newaxis, np.newaxis] / 2) ** 2
        mask = squared_distances <= radius_squared
        sun_above_horizon = batch_sun_vectors[..., 2] > 0
        mask &= sun_above_horizon[:, np.newaxis, :]
        return np.any(mask, axis=0)
    
    @staticmethod
    @jit(nopython = True, parallel=False)
    def _calculate_rotor_shadow_batch3(lines_3d, wind_dir_batch, sun_vectors_batch, src_D):
        n_sources, n_receivers, _ = lines_3d.shape
        n_times = sun_vectors_batch.shape[1]
        result = np.zeros((n_receivers, n_times), dtype=np.float32)
        radii_squared = (src_D / 2.0) ** 2

        for t in prange(n_times):
            wind_dir = wind_dir_batch[t]
            for i in range(n_receivers):
                for k in range(n_sources):
                    sun_vector = sun_vectors_batch[k, t]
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
    def _calculate_tower_shadow_batch(lines_3d, sun_vectors_batch, tower_diameter):
        sun_perp = np.stack([
            -sun_vectors_batch[..., 1],
            sun_vectors_batch[..., 0],
            np.zeros_like(sun_vectors_batch[..., 0])
        ], axis=-1)
        sun_perp_norm = np.linalg.norm(sun_perp[..., :2], axis=-1, keepdims=True)
        sun_perp = np.divide(
            sun_perp,
            sun_perp_norm,
            out=np.zeros_like(sun_perp),
            where=sun_perp_norm != 0
        )

        sun_xy_norm = np.linalg.norm(sun_vectors_batch[..., :2], axis=-1)
        sun_elevation = np.divide(
            sun_vectors_batch[..., 2],
            sun_xy_norm,
            out=np.zeros_like(sun_vectors_batch[..., 2]),
            where=sun_xy_norm != 0
        )

        perp_dist = np.einsum('ikl, ijl -> ijk', sun_vectors_batch[..., :2], lines_3d[..., :2])
        parallel_dist = np.abs(np.einsum('ikl, ijl -> ijk', sun_perp[..., :2], lines_3d[..., :2]))

        lines_xy_norm = np.linalg.norm(lines_3d[..., :2], axis=-1)
        receiver_elevation = np.where(
            lines_xy_norm > 0,
            lines_3d[..., 2] / lines_xy_norm,
            np.inf
        )

        perp_mask = perp_dist < 0
        parallel_mask = parallel_dist > (tower_diameter / 2)[:, np.newaxis, np.newaxis]
        elevation_mask = (
            (sun_elevation[:, np.newaxis, :] > 0) &
            (sun_elevation[:, np.newaxis, :] <= receiver_elevation[:, :, np.newaxis])
        )

        shadow_mask = (~perp_mask) & (~parallel_mask) & elevation_mask
        return np.any(shadow_mask, axis=0)

    
    @staticmethod
    @jit(nopython=True, parallel=False)
    def _calculate_tower_shadow_batch3(lines_3d, sun_vectors_batch, tower_diameter):
        tower_radius = tower_diameter / 2
        n_sources, n_receivers, _ = lines_3d.shape
        n_times = sun_vectors_batch.shape[1]
        result = np.zeros((n_receivers, n_times), dtype=np.bool_)

        for j in prange(n_receivers):
            for k in range(n_times):
                for i in range(n_sources):
                    sun_vector = sun_vectors_batch[i, k]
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
        
        n_times = sun_vectors.shape[1]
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
                        sun_vectors[:, batch_start:batch_end],
                        self.turbine_diameter
                        )
                    tower_shadow_batch = 0
                
                elif mode.lower() == "tower":
                    tower_shadow_batch = self._calculate_tower_shadow_batch(
                        lines_3d,
                        sun_vectors[:, batch_start:batch_end],
                        self.tower_diameter
                    )
                    rotor_shadow_batch = 0
                    
                    
                elif mode.lower() == "both":
                    rotor_shadow_batch = self._calculate_rotor_shadow_batch(
                        lines_3d,
                        wind_dir[batch_start:batch_end],
                        sun_vectors[:, batch_start:batch_end],
                        self.turbine_diameter
                        )
                    
                    tower_shadow_batch = self._calculate_tower_shadow_batch(
                        lines_3d,
                        sun_vectors[:, batch_start:batch_end],
                        self.tower_diameter
                    )
                    
                elif mode.lower() == "test":
                    start_time = time.time()
                    rotor_shadow_batch = self._calculate_rotor_shadow_batch(
                        lines_3d,
                        wind_dir[batch_start:batch_end],
                        sun_vectors[:, batch_start:batch_end],
                        self.turbine_diameter
                        )
                    time1 = (time.time() - start_time)
                    
                    start_time = time.time()
                    tower_shadow_batch = self._calculate_rotor_shadow_batch2(
                        lines_3d,
                        wind_dir[batch_start:batch_end],
                        sun_vectors[:, batch_start:batch_end],
                        self.turbine_diameter
                        )
                    time2 = (time.time() - start_time)
                    np.testing.assert_array_equal(rotor_shadow_batch, tower_shadow_batch)
                    print(time1, time2)

                
                elif mode.lower() == "test2":
                    start_time = time.time()
                    rotor_shadow_batch = self._calculate_tower_shadow_batch(
                        lines_3d,
                        sun_vectors[:, batch_start:batch_end],
                        self.tower_diameter
                    )
                    time1 = (time.time() - start_time)
                    
                    start_time = time.time()
                    tower_shadow_batch = self._calculate_tower_shadow_batch2(
                        lines_3d,
                        sun_vectors[:, batch_start:batch_end],
                        self.tower_diameter
                    )
                    time2 = (time.time() - start_time)
                    np.testing.assert_array_equal(rotor_shadow_batch, tower_shadow_batch)
                    print(time1, time2)
                rotor_shadow[:, batch_start:batch_end] = rotor_shadow_batch
                tower_shadow[:, batch_start:batch_end] = tower_shadow_batch
                pbar.update(1)
        
        return rotor_shadow.reshape(*original_shape, -1), tower_shadow.reshape(*original_shape, -1)
    
    def _get_grid(self, grid):
        if grid is None:
            grid = HorizontalGrid()
        if isinstance(grid, Grid):
            plane = grid.plane
            grid = grid(x_i=grid.x, y_i=grid.y, h_i=grid.h)
        else:
            raise NotImplementedError('The grid must be instance of Grid or None')
        return grid + (plane, )

    def shadow_map(self, rec_crs = "EPSG:4326", mode = "both", grid=None):
        if grid is None:
            grid = HorizontalGrid(h=0)
        X, Y, x_j, y_j, h_j, _ = self._get_grid(grid)
        rotor_shadow, tower_shadow = self.__call__(x_j, y_j, h_j, rec_crs, mode)
        return xr.Dataset({'Rotor shadow': (('y', 'x', 'time'),
                                                          rotor_shadow.reshape(X.shape + (rotor_shadow.shape[1:]))),
                           'Tower shadow': (('y', 'x', 'time'),
                                                    tower_shadow.reshape(X.shape + (rotor_shadow.shape[1:])))},
                          coords={'x': X[0], 'y': Y[:, 0], 'time' : self.time})
        
    def plot_shadow(self, rec_crs = "EPSG:4326", mode = "both", grid=None, time_range=None, norm = None):
        smap = self.shadow_map(rec_crs, mode, grid)
        if time_range is not None:
            start_time, end_time = time_range
            smap = smap.sel(time=slice(start_time, end_time))
        
        shadow_hours = np.sum(smap["Rotor shadow"] + smap["Tower shadow"], axis=-1) /self.freq
        
        fig, ax = plt.subplots(figsize=(10, 8))
        cf = ax.pcolorfast(smap.x, smap.y, shadow_hours.values, cmap="jet", norm=norm)
        plt.colorbar(cf, ax=ax, label="Shadow Hours per Day")
        ax.set(xlabel="X", 
            ylabel="Y",
            title="Shadow Map")
        ax.scatter(self.src_x, self.src_y, color="k", label="Source")
        ax.legend()
        ax.set_aspect('equal')
        plt.tight_layout()
        plt.show()

        
        return fig, ax
        
    def animate_shadow(self, rec_crs = "EPSG:4326", mode = "both", grid=None, time_range=None, step=1, interval=100, save_path=None):
        smap = self.shadow_map(rec_crs, mode, grid)

        fig, ax = plt.subplots(figsize=(12, 8))
        plt.subplots_adjust(right=0.85)

        if time_range is not None:
            start_time, end_time = time_range
            times = smap.time.sel(time=slice(start_time, end_time)).values[::step]
        else:
            times = smap.time.values[::step]

        rotor_patch = plt.Rectangle((0, 0), 1, 1, fc='red', alpha=0.7)
        tower_patch = plt.Rectangle((0, 0), 1, 1, fc='blue', alpha=0.7)
        overlap_patch = plt.Rectangle((0, 0), 1, 1, fc='darkviolet', alpha=0.7)

        sources = ax.scatter(self.src_x, self.src_y, color="k", label='Sources') # might need to rework
        timestamp = ax.text(0.02, 0.98, '', transform=ax.transAxes, verticalalignment='top')

        ax.legend(
            [rotor_patch, tower_patch, overlap_patch, sources],
            ['Rotor shadow', 'Tower shadow', 'Overlapping shadow', 'Sources'],
            loc='center left',
            bbox_to_anchor=(1.02, 0.5)
        )

        extent = [smap.x.min(), smap.x.max(), smap.y.min(), smap.y.max()]

        template = smap['Rotor shadow'].isel(time=0).squeeze()
        empty_mask = np.ones_like(template, dtype=bool)

        rotor_shadow = np.ma.masked_array(np.zeros_like(template), mask=empty_mask)
        tower_shadow = np.ma.masked_array(np.zeros_like(template), mask=empty_mask)
        overlap_shadow = np.ma.masked_array(np.zeros_like(template), mask=empty_mask)

        im_rotor = ax.imshow(rotor_shadow, extent=extent, origin='lower', alpha=0.7, cmap='Reds_r')
        im_tower = ax.imshow(tower_shadow, extent=extent, origin='lower', alpha=0.7, cmap='Blues_r')
        im_overlap = ax.imshow(overlap_shadow, extent=extent, origin='lower', alpha=0.7, cmap='RdPu_r')

        def update(frame):
            rotor = smap['Rotor shadow'].sel(time=times[frame]).squeeze()
            tower = smap['Tower shadow'].sel(time=times[frame]).squeeze()
            overlap = np.logical_and(rotor, tower)

            rotor_masked = np.ma.masked_where(np.logical_or(~rotor, overlap), rotor.astype(float))
            tower_masked = np.ma.masked_where(np.logical_or(~tower, overlap), tower.astype(float))
            overlap_masked = np.ma.masked_where(~overlap, overlap.astype(float))

            im_rotor.set_array(rotor_masked)
            im_tower.set_array(tower_masked)
            im_overlap.set_array(overlap_masked)
            timestamp.set_text(str(times[frame]))

            return im_rotor, im_tower, im_overlap, timestamp

        anim = FuncAnimation(
            fig, update, frames=len(times), interval=interval, blit=False
        )

        if save_path:
            anim.save(save_path, writer='pillow')
            print(f"Animation saved to {save_path}")

        plt.show()
        return anim
    
    def shadow_calendar(self, rec_x, rec_y, rec_h=0, rec_crs="EPSG:4326", mode="both", time_range=None):
        rotor_shadow, tower_shadow = self.__call__(
            rec_x=rec_x, rec_y=rec_y, rec_h=rec_h, rec_crs=rec_crs, mode=mode
        )

        times = (pd.to_datetime(self.time.sel(time=slice(*time_range))) 
                if time_range else pd.to_datetime(self.time))
        
        dates = times.date
        times_of_day = times.time
        unique_dates = np.unique(dates)
        n_series = rotor_shadow.shape[0]
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        base_colors = ['red', 'blue', 'green', 'orange', 'purple', 
                    'brown', 'pink', 'gray', 'olive', 'cyan']
        legend_patches = []
        
        for i in range(n_series):
            shadow_2d = np.full((1440, len(unique_dates)), np.nan)
            
            for idx, (date, time) in enumerate(zip(dates, times_of_day)):
                x_index = np.where(unique_dates == date)[0][0]
                y_index = time.hour * 60 + time.minute
                
                if rotor_shadow[i, idx] and tower_shadow[i, idx]:
                    shadow_2d[y_index, x_index] = 3
                elif rotor_shadow[i, idx]:
                    shadow_2d[y_index, x_index] = 1
                elif tower_shadow[i, idx]:
                    shadow_2d[y_index, x_index] = 2

            base_rgba = to_rgba(base_colors[i % len(base_colors)])
            cmap = ListedColormap([
                (0, 0, 0, 0),
                (*base_rgba[:3], 0.2),
                (*base_rgba[:3], 0.55),
                (*base_rgba[:3], 1.0)
            ])

            x = mdates.date2num(pd.to_datetime(unique_dates))
            y = np.arange(1440)
            X, Y = np.meshgrid(x, y)
            ax.pcolormesh(X, Y, shadow_2d, cmap=cmap, shading='auto', vmin=0, vmax=3)

            legend_patches.extend([
                mpatches.Patch(color=(*base_rgba[:3], 1.0), label=f'Point {i+1} Both'),
                mpatches.Patch(color=(*base_rgba[:3], 0.55), label=f'Point {i+1} Tower'),
                mpatches.Patch(color=(*base_rgba[:3], 0.2), label=f'Point {i+1} Rotor')
            ])

        ax.legend(handles=legend_patches, 
                loc='lower center', 
                bbox_to_anchor=(0.5, -0.3), 
                ncol=len(legend_patches)//3)

        ax.xaxis_date()
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_minor_locator(mdates.DayLocator(interval=7))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

        ax.set_ylim(0, 1440)
        ax.set_yticks(np.arange(0, 1440, 120))
        ax.set_yticklabels([f'{h:02d}:00' for h in range(0, 24, 2)])

        ax.set_xlabel('Date')
        ax.set_ylabel('Time of Day')
        ax.set_title('Shadow Map Visualization')
        plt.tight_layout()
        plt.grid(True, linestyle=':', alpha=0.7)

        fig.patch.set_alpha(0)
        ax.patch.set_alpha(0)
        plt.show()
        
        return fig, ax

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
    from scipy.interpolate import interp1d

    from py_wake.examples.data import example_data_path
    from py_wake.flow_map import XYGrid
    from py_wake.literature.gaussian_models import Bastankhah_PorteAgel_2014
    from py_wake.site import XRSite
    from py_wake.wind_turbines import WindTurbine
    from py_wake.wind_turbines.power_ct_functions import CubePowerSimpleCt

    d = np.load(example_data_path + "/time_series.npz")
    n_days=30
    wd, ws, ws_std = [d[k][:6*24*n_days] for k in ['wd', 'ws', 'ws_std']]
    ti = np.minimum(ws_std/ws,.5)
    time_stamp = pd.date_range("2024-01-01 12:00:00", "2024-12-31 23:59:59", freq="min")
    ws = np.ones(len(time_stamp))*10
    wd = np.random.uniform(90, 90, len(time_stamp))
    wt = WindTurbine(name="test",
                        diameter=80,
                        hub_height=70,
                        powerCtFunction=CubePowerSimpleCt(ws_cutin=3, ws_cutout=25, ws_rated=12,
                                                            power_rated=2000, power_unit='kW',
                                                            ct=8 / 9, additional_models=[]),
                        tower_diameter=np.array([50]),
                        solidityFunction=interp1d([0, 40], [1, 1], kind = 'linear')
                        )

    x, y = [12, 12.02, 12.005, 12.01], [55, 55.02, 55.01, 55.02]
    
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
    
    src_crs = "EPSG:4326"
    sm = sim_res_time.shadow_model(src_crs)
    
    rec_crs = "EPSG:4326"
    mode = "both"

    xx = np.linspace(11.99, 12.03, 50)
    yy = np.linspace(54.99, 55.03, 50)
    rec_x, rec_y = np.meshgrid(xx, yy)
    
    # shadow_map = sm.shadow_map(rec_crs, mode, grid=XYGrid(x=np.linspace(11.99, 12.03, 50), y=np.linspace(54.99, 55.03, 50), h=0))
    # print(shadow_map)
    
    sm.plot_shadow(rec_crs, mode, grid=XYGrid(x=np.linspace(11.99, 12.03, 60), y=np.linspace(54.99, 55.03, 60), h=0))
    
    # sm.animate_shadow(rec_crs, mode, 
    #                 grid=XYGrid(x=np.linspace(11.99, 12.03, 50), 
    #                            y=np.linspace(54.99, 55.03, 50), 
    #                            h=0))
    
    # rec_x, rec_y = [12.0255, 12.025, 12.015], [55.023, 55.024, 55.005]
    # sm.shadow_calendar(rec_x, rec_y, mode=mode)
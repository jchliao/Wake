import itertools
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

from py_wake.flow_map import Grid, HorizontalGrid, Points
from py_wake.shadow_models.shadow_base import ShadowMap, ShadowResult
from py_wake.shadow_models.suncalc import solar_position
from py_wake.shadow_models.utm_converter import CoordinateConverter

try:
    from numba import jit, prange

    is_numba_available = True
except Exception as e:
    warnings.warn(
        f"Numba not available ({
            e.__class__.__name__}). Using slower NumPy implementations.",
        RuntimeWarning,
    )
    is_numba_available = False

    def jit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]

        def decorator(func):
            return func

        return decorator

    def prange(*args):
        return range(*args)


class ShadowModel:
    def __init__(
        self,
        src_x,
        src_y,
        src_h,
        turbine_diameter,
        tower_diameter,
        time,
        wind_direction,
        src_crs="EPSG:4326",
        elevation_function=lambda x, y: np.zeros(np.shape(x)),
    ):
        """
        Model for calculating shadow flicker from wind turbines.

        Calculates rotor and tower shadows based on turbine positions,
        sun position and wind direction.

        Parameters
        ----------
        src_x : array-like
            X coordinates of turbines
        src_y : array-like
            Y coordinates of turbines
        src_h : array-like
            Hub heights of turbines
        src_crs : str
            Coordinate reference system of turbine positions
        turbine_diameter : float or array-like
            Rotor diameter(s) of turbines
        tower_diameter : float or array-like
            Tower diameter(s) of turbines
        time : DatetimeIndex or array-like
            Timestamps for shadow calculation
        wind_direction : array-like
            Wind direction angles in degrees
        elevation_function : callable, optional
            Function to calculate terrain elevation, by default returns zero
            elevation
        """
        self.elevation_function = elevation_function
        self.src_x, self.src_y = src_x, src_y
        if src_crs != "EPSG:4326":
            raise ValueError(
                "Only EPSG:4326 is currently supported for turbine positions"
            )
        self.src_crs = src_crs
        self.src_converter = CoordinateConverter(
            self.src_x, self.src_y, self.src_crs)
        self.turbine_diameter = np.zeros_like(src_x) + turbine_diameter
        self.tower_diameter = np.zeros_like(src_x) + tower_diameter
        self.src_h = np.zeros_like(src_x) + src_h
        self.time = pd.DatetimeIndex(time)

        if self.time.tz is None:
            self.time = self.time.tz_localize("UTC")

        if len(self.time) > 1:
            time_diffs = np.diff(time)
            # All samples are consistent
            if not np.all(time_diffs == time_diffs[0]):
                raise ValueError(
                    "Inconsistent sampling rate detected in time series")
            try:
                seconds = time_diffs[0].total_seconds()
            except AttributeError:
                seconds = time_diffs[0].astype("timedelta64[s]").astype(float)

            self.freq = 3600 / seconds
        else:
            self.freq = np.inf
        self.wind_direction_angles = wind_direction
        self.turbine_dir_vector = np.column_stack(
            (
                -np.sin(np.radians(self.wind_direction_angles)),
                -np.cos(np.radians(self.wind_direction_angles)),
                np.zeros_like(self.wind_direction_angles),
            )
        )
        self.src_z = elevation_function(src_x, src_y) + self.src_h

        if np.any(self.src_h < self.turbine_diameter / 2):
            raise ValueError(
                "Rotor hub height cannot be less than half the rotor diameter!"
            )

        self.n_src = len(src_x)
        self.use_numba = is_numba_available
        self.memory_warning_limit = 1  # GB

    @staticmethod
    # (i:n_sources, j:n_receivers, k:n_times, l:n_dim)
    def _calculate_rotor_shadow_batch_numpy(
            lines_3d, batch_wind_dir, batch_sun_vectors, src_D):
        denom = np.einsum("kl, ikl -> ik", batch_wind_dir, batch_sun_vectors)
        epsilon = 1e-8
        denom = np.where(denom == 0, epsilon, denom)
        si = (-np.einsum("ijl, kl -> ijk", lines_3d,
              batch_wind_dir) / denom[:, np.newaxis, :])
        Psi_minus_center = (lines_3d[:,
                                     :,
                                     np.newaxis,
                                     :] + si[...,
                                             np.newaxis] * batch_sun_vectors[:,
                                                                             np.newaxis,
                                                                             :,
                                                                             :])
        squared_distances = np.sum(Psi_minus_center**2, axis=-1)
        radius_squared = (src_D[:, np.newaxis, np.newaxis] / 2) ** 2
        mask = squared_distances <= radius_squared
        sun_above_horizon = batch_sun_vectors[..., 2] > 0
        mask &= sun_above_horizon[:, np.newaxis, :]
        return mask

    @staticmethod
    @jit(nopython=True, parallel=True, fastmath=True)
    def _calculate_rotor_shadow_batch_numba(
        lines_3d, wind_dir_batch, sun_vectors_batch, turbine_diameters
    ):
        n_sources, n_receivers, _ = lines_3d.shape
        n_times = sun_vectors_batch.shape[1]
        result = np.zeros((n_sources, n_receivers, n_times), dtype=np.bool_)
        radii_squared = (turbine_diameters / 2.0) ** 2

        for t in range(n_times):
            wind_dir = wind_dir_batch[t]
            for i in range(n_receivers):
                for k in range(n_sources):
                    sun_vector = sun_vectors_batch[k, t]
                    if sun_vector[2] <= 0:
                        continue

                    denom = wind_dir[0] * sun_vector[0] + wind_dir[1] * \
                        sun_vector[1] + wind_dir[2] * sun_vector[2]

                    if abs(denom) < 1e-10:
                        continue

                    line = lines_3d[k, i]
                    numerator = line[0] * wind_dir[0] + \
                        line[1] * wind_dir[1] + line[2] * wind_dir[2]
                    si = -numerator / denom

                    if si >= 0:
                        continue

                    x = line[0] + si * sun_vector[0]
                    y = line[1] + si * sun_vector[1]
                    z = line[2] + si * sun_vector[2]
                    dist_squared = x * x + y * y + z * z

                    if dist_squared <= radii_squared[k]:
                        result[k, i, t] = True

        return result

    @staticmethod
    def _calculate_tower_shadow_batch_numpy(
            lines_3d,
            sun_vectors_batch,
            tower_diameter,
            tower_height):
        sun_perp = np.stack([-sun_vectors_batch[..., 1], sun_vectors_batch[..., 0],
                            np.zeros_like(sun_vectors_batch[..., 0]),], axis=-1,)
        sun_perp_norm = np.linalg.norm(
            sun_perp[..., :2], axis=-1, keepdims=True)
        sun_perp = np.divide(sun_perp, sun_perp_norm, out=np.zeros_like(
            sun_perp), where=sun_perp_norm != 0,)

        sun_xy_norm = np.linalg.norm(sun_vectors_batch[..., :2], axis=-1)
        sun_elevation = np.divide(sun_vectors_batch[..., 2], sun_xy_norm, out=np.zeros_like(
            sun_vectors_batch[..., 2]), where=sun_xy_norm != 0)

        perp_dist = np.einsum(
            "ikl, ijl -> ijk", sun_vectors_batch[..., :2], lines_3d[..., :2])
        parallel_dist = np.abs(
            np.einsum("ikl, ijl -> ijk", sun_perp[..., :2], lines_3d[..., :2]))

        lines_xy_norm = np.linalg.norm(lines_3d[..., :2], axis=-1)
        receiver_elevation = np.where(
            lines_xy_norm > 0, lines_3d[..., 2] / lines_xy_norm, np.inf)

        perp_mask = perp_dist < 0
        parallel_mask = parallel_dist > (
            tower_diameter / 2)[:, np.newaxis, np.newaxis]
        elevation_mask = (sun_elevation[:, np.newaxis, :] > 0) & (
            sun_elevation[:, np.newaxis, :] <= receiver_elevation[:, :, np.newaxis])

        shadow_mask = (~perp_mask) & (~parallel_mask) & elevation_mask
        return shadow_mask

    @staticmethod
    @jit(nopython=True, parallel=True, fastmath=True)
    def _calculate_tower_shadow_batch_numba(
            lines_3d,
            sun_vectors_batch,
            tower_diameters,
            tower_heights):
        """Calculate tower shadows using Numba optimization."""
        n_sources, n_receivers, _ = lines_3d.shape
        n_times = sun_vectors_batch.shape[1]
        result = np.zeros((n_sources, n_receivers, n_times), dtype=np.bool_)
        tower_radii_squared = (tower_diameters / 2) ** 2

        for t in prange(n_times):
            for i in range(n_receivers):
                for k in range(n_sources):
                    sun_vector = sun_vectors_batch[k, t]
                    if sun_vector[2] <= 0:
                        continue
                    denom = (
                        sun_vector[0] * sun_vector[0] +
                        sun_vector[1] * sun_vector[1]
                    )
                    if abs(denom) < 1e-6:
                        continue

                    line = lines_3d[k, i]

                    numerator = line[0] * sun_vector[0] + \
                        line[1] * sun_vector[1]
                    t_val = numerator / denom

                    if t_val <= 0:
                        continue

                    tower_to_intersect_x = t_val * sun_vector[0] - line[0]
                    tower_to_intersect_y = t_val * sun_vector[1] - line[1]
                    tower_to_intersect_z = t_val * sun_vector[2] - line[2]

                    local_y_squared = (
                        tower_to_intersect_x *
                        tower_to_intersect_x +
                        tower_to_intersect_y *
                        tower_to_intersect_y)

                    if (
                            local_y_squared <= tower_radii_squared[k] and tower_to_intersect_z >= -
                            tower_heights[k] and tower_to_intersect_z <= 0):
                        result[k, i, t] = True

        return result

    def shadow_tracing(
            self,
            rec_x,
            rec_y,
            rec_z,
            wind_dir,
            sun_vectors,
            mode: str = "both",
            verbose: bool = True,
            time_batch_size: int = 1000,
            receptor_batch_size: int = 5000,
            turbine_batch_size: int = 10):
        """
        Calculate shadow presence with efficient multi-dimensional batching.

        Parameters
        ----------
        rec_x, rec_y, rec_z : array-like
            Receptor coordinates
        wind_dir : array-like
            Wind directions for each time step
        sun_vectors : array-like
            Sun vectors for each time step
        mode : str, optional
            'rotor', 'tower', or 'both'
        time_batch_size : int, optional
            Number of time steps to process in each batch
        receptor_batch_size : int, optional
            Number of receptors to process in each batch
        turbine_batch_size : int, optional
            Number of turbines to process in each batch

        Returns
        -------
        rotor_shadow, tower_shadow : tuple of ndarray or None
            Boolean arrays indicating shadow presence
        """

        original_shape = rec_x.shape
        rec_x, rec_y, rec_z = map(np.ravel, (rec_x, rec_y, rec_z))

        n_times = sun_vectors.shape[1]
        src_x, src_y, _, _ = self.src_converter.to_utm()
        n_turbines = len(src_x)
        n_receptors = len(rec_x)

        self.result_size_check(n_times, n_turbines, n_receptors, mode)

        rotor_shadow = None
        tower_shadow = None
        if mode in ["rotor", "both", "combined"]:
            rotor_shadow = np.zeros(
                (n_turbines, n_receptors, n_times), dtype=np.bool_)
        if mode in ["tower", "both", "combined"]:
            tower_shadow = np.zeros(
                (n_turbines, n_receptors, n_times), dtype=np.bool_)

        all_rec_coords = np.column_stack((rec_x, rec_y, rec_z))
        all_src_coords = np.column_stack((src_x, src_y, self.src_z))

        time_batches = [
            (t, min(t + time_batch_size, n_times))
            for t in range(0, n_times, time_batch_size)
        ]
        receptor_batches = [
            (r, min(r + receptor_batch_size, n_receptors))
            for r in range(0, n_receptors, receptor_batch_size)
        ]
        turbine_batches = [
            (s, min(s + turbine_batch_size, n_turbines))
            for s in range(0, n_turbines, turbine_batch_size)
        ]

        total_batches = len(time_batches) * \
            len(receptor_batches) * len(turbine_batches)

        with tqdm(total=total_batches, desc="Processing shadow batches", disable=not verbose) as pbar:
            for ((t_start, t_end), (r_start, r_end), (s_start, s_end)) in itertools.product(
                    time_batches, receptor_batches, turbine_batches):

                time_slice = slice(t_start, t_end)
                r_slice = slice(r_start, r_end)
                s_slice = slice(s_start, s_end)

                batch_wind_dir = wind_dir[time_slice]
                batch_sun_vectors = sun_vectors[:, time_slice]
                batch_rec_coords = all_rec_coords[r_start:r_end]
                batch_src_coords = all_src_coords[s_start:s_end]

                batch_src_reshaped = batch_src_coords.reshape(-1, 1, 3)
                batch_rec_reshaped = batch_rec_coords.reshape(1, -1, 3)
                batch_lines_3d = batch_src_reshaped - batch_rec_reshaped

                if (mode.lower() in ["rotor", "both",
                                     "combined"] and rotor_shadow is not None):
                    calculator = (
                        self._calculate_rotor_shadow_batch_numba if self.use_numba else self._calculate_rotor_shadow_batch_numpy)
                    rotor_shadow[s_slice, r_slice, time_slice] = calculator(
                        batch_lines_3d, batch_wind_dir, batch_sun_vectors, self.turbine_diameter)

                if (mode.lower() in ["tower", "both",
                                     "combined"] and tower_shadow is not None):
                    calculator = (
                        self._calculate_tower_shadow_batch_numba if self.use_numba else self._calculate_tower_shadow_batch_numpy)
                    tower_shadow[s_slice,
                                 r_slice,
                                 time_slice] = calculator(batch_lines_3d,
                                                          batch_sun_vectors,
                                                          self.tower_diameter,
                                                          self.src_h[s_slice]if hasattr(self.src_h,
                                                                                        "__len__")else self.src_h)

                pbar.update(1)
                pbar.set_description(
                    f"Processing: time {
                        t_start + 1}-{t_end}/{n_times}, "f"receptors {
                        r_start + 1}-{r_end}/{n_receptors}, " f"turbines {
                        s_start + 1}-{s_end}/{n_turbines}")

        new_shape = (n_turbines,) + original_shape + (n_times,)
        if rotor_shadow is not None:
            rotor_shadow = rotor_shadow.reshape(new_shape)
        if tower_shadow is not None:
            tower_shadow = tower_shadow.reshape(new_shape)

        return rotor_shadow, tower_shadow

    def result_size_check(self, n_times, n_turbines, n_receptors, mode):
        array_size = n_turbines * n_receptors * \
            n_times * np.dtype(np.bool_).itemsize
        n_arrays = 2 if mode == "both" else 1
        size_gb = array_size / (1024**3) * n_arrays
        if size_gb > self.memory_warning_limit:  # Warning threshold of 1GB
            warnings.warn(
                f"Large shadow arrays detected! The shadow array will use {
                    size_gb:.2f} GB of memory.", RuntimeWarning)

    def _get_grid(self, grid):
        if grid is None:
            def f(x, N=20, ext=.1):
                ext *= np.max([1, (np.max(x) - np.min(x))])
                return np.linspace(np.min(x) - ext, np.max(x) + ext, N)
            grid = HorizontalGrid(f(self.src_x), f(self.src_y), h=0)
            return grid(self.src_x, self.src_y, 0) + (None,)
        if isinstance(grid, Grid):
            plane = grid.plane
            grid = grid(x_i=grid.x, y_i=grid.y, h_i=grid.h)
        else:
            raise NotImplementedError(
                "The grid must be instance of Grid or None")
        return grid + (plane,)

    def run(self, grid=None, rec_crs="EPSG:4326", mode="both", verbose=True):
        """
        Calculate shadow time series for a grid or discrete points

        This function determines whether to return a ShadowMap (for grid-based calculations)
        or a ShadowResult (for receptor-based calculations) based on the provided grid type.

        Parameters
        ----------
        grid : HorizontalGrid, Points, or None
            - If HorizontalGrid: performs grid-based calculation (returns ShadowMap)
            - If Points: performs receptor-based calculation (returns ShadowResult)
            - If None: creates default HorizontalGrid with h=0 (returns ShadowMap)
        rec_crs : str, default "EPSG:4326"
            Coordinate reference system of coordinates
        mode : str, default "both"
            Shadow type to calculate: "rotor", "tower", or "both"
        verbose : bool, default True
            If True, prints progress information

        Returns
        -------
        ShadowMap or ShadowResult
            Shadow calculation results in appropriate format
        """
        # if grid is None:
        #     grid = HorizontalGrid()

        X, Y, x_j, y_j, h_j, _ = self._get_grid(grid)

        is_points = isinstance(grid, Points)

        rotor_shadow, tower_shadow = self.__call__(
            x_j, y_j, h_j, rec_crs, mode, verbose)

        n_turbines = len(self.src_x)

        attrs = {
            "created": np.datetime64("now").astype(str),
            "model": "ShadowModel",
            "tz": str(self.time.tz),
            "freq": self.freq,
            "src_crs": self.src_crs,
            "mode": mode,
        }

        if is_points:
            n_receptors = len(x_j)

            data_vars = {
                "rec_x": ("rec", x_j),
                "rec_y": ("rec", y_j),
                "rec_h": ("rec", h_j),
                "src_x": ("wt", self.src_x),
                "src_y": ("wt", self.src_y),
                "src_h": ("wt", self.src_h),
                "turbine_diameter": ("wt", self.turbine_diameter),
                "tower_diameter": ("wt", self.tower_diameter),
            }

            if mode == "combined":
                data_vars["Combined shadow"] = (
                    ("wt", "rec", "time"),
                    rotor_shadow | tower_shadow,
                )
            else:
                if mode in ["rotor", "both"]:
                    data_vars["Rotor shadow"] = (
                        ("wt", "rec", "time"), rotor_shadow)

                if mode in ["tower", "both"]:
                    data_vars["Tower shadow"] = (
                        ("wt", "rec", "time"), tower_shadow)

            coords = {
                "wt": np.arange(n_turbines),
                "rec": np.arange(n_receptors),
                "time": self.time,
            }

            attrs["result_type"] = "ShadowResult"
            dataset = xr.Dataset(data_vars=data_vars,
                                 coords=coords, attrs=attrs)

            return ShadowResult(dataset)
        else:
            data_vars = {
                "src_x": ("wt", self.src_x),
                "src_y": ("wt", self.src_y),
                "src_h": ("wt", self.src_h),
                "turbine_diameter": ("wt", self.turbine_diameter),
                "tower_diameter": ("wt", self.tower_diameter),
            }

            if mode == "combined":
                combined_shadow = rotor_shadow | tower_shadow
                data_vars["Combined shadow"] = (
                    ("wt", "y", "x", "time"),
                    combined_shadow.reshape(
                        (n_turbines,) + X.shape + (combined_shadow.shape[2],)
                    ),
                )
            else:
                if mode in ["rotor", "both"]:
                    data_vars["Rotor shadow"] = (
                        ("wt", "y", "x", "time"),
                        rotor_shadow.reshape(
                            (n_turbines,) + X.shape + (rotor_shadow.shape[2],)
                        ),
                    )

                if mode in ["tower", "both"]:
                    data_vars["Tower shadow"] = (
                        ("wt", "y", "x", "time"),
                        tower_shadow.reshape(
                            (n_turbines,) + X.shape + (tower_shadow.shape[2],)
                        ),
                    )

            coords = {
                "wt": np.arange(n_turbines),
                "x": X[0],
                "y": Y[:, 0],
                "time": self.time,
            }
            attrs["result_type"] = "ShadowMap"
            dataset = xr.Dataset(data_vars=data_vars,
                                 coords=coords, attrs=attrs)

            return ShadowMap(dataset)

    def __call__(
            self,
            rec_x,
            rec_y,
            rec_h,
            rec_crs,
            mode: str = "both",
            verbose: bool = True):
        rec_x = np.atleast_1d(rec_x)
        rec_y = np.atleast_1d(rec_y)
        rec_h = np.ones_like(rec_x) * rec_h
        rec_z = self.elevation_function(rec_x, rec_y) + rec_h
        rec_converter = CoordinateConverter(rec_x, rec_y, rec_crs)

        longitude, latitude = self.src_converter.to_wgs84()
        sun_vectors, _ = solar_position(self.time, latitude, longitude)

        rec_x, rec_y, _, _ = rec_converter.to_utm(
            *self.src_converter.get_zone())

        rotor_shadow, tower_shadow = self.shadow_tracing(
            rec_x, rec_y, rec_z, self.turbine_dir_vector, sun_vectors, mode, verbose)
        return rotor_shadow, tower_shadow


def main():
    if __name__ == "__main__":
        from matplotlib.colors import LogNorm

        from py_wake.examples.data import example_data_path
        from py_wake.flow_map import XYGrid
        from py_wake.literature.gaussian_models import Bastankhah_PorteAgel_2014
        from py_wake.site import XRSite
        from py_wake.wind_turbines import WindTurbine
        from py_wake.wind_turbines.power_ct_functions import CubePowerSimpleCt

        d = np.load(example_data_path + "/time_series.npz")
        n_days = 30
        wd, ws, ws_std = [d[k][: 6 * 24 * n_days]
                          for k in ["wd", "ws", "ws_std"]]
        ti = np.minimum(ws_std / ws, 0.5)
        time_stamp = pd.date_range(
            "2024-12-01 12:00:00",
            "2024-12-01 23:59:59",
            freq="min",
            tz="Europe/Copenhagen")
        ws = np.ones(len(time_stamp)) * 10
        wd = np.random.uniform(0, 0, len(time_stamp))
        wt = WindTurbine(
            name="test",
            diameter=100,
            hub_height=200,
            powerCtFunction=CubePowerSimpleCt(
                ws_cutin=3,
                ws_cutout=25,
                ws_rated=12,
                power_rated=2000,
                power_unit="kW",
                ct=8 / 9,
                additional_models=[],
            ),
            tower_diameter=np.array(
                [100]))

        x, y = [12, 11.99, 11.985], [55, 55.01, 54.99]
        f = [0.036, 0.039, 0.052, 0.07, 0.084, 0.064,
             0.086, 0.118, 0.152, 0.147, 0.1, 0.052]
        A = [9.177, 9.782, 9.532, 9.91, 10.043, 9.594,
             9.584, 10.515, 11.399, 11.687, 11.637, 10.088]
        k = [2.393, 2.447, 2.412, 2.592, 2.756, 2.596,
             2.584, 2.549, 2.471, 2.607, 2.627, 2.326]
        wds = np.linspace(0, 360, len(f), endpoint=False)
        ti = 0.1

        site = XRSite(
            ds=xr.Dataset(
                data_vars={
                    "WS": 10, "P": (
                        "wd", f), "TI": ti}, coords={
                    "wd": wds}))

        wf_model = Bastankhah_PorteAgel_2014(site, wt, k=0.0324555)
        sim_res_time = wf_model(
            x,
            y,  # wind turbine positions
            wd=wd,  # Wind direction time series
            ws=ws,  # Wind speed time series
            time=time_stamp,  # time stamps
            TI=ti,  # turbulence intensity time series
        )
        src_crs = "EPSG:4326"
        sm = sim_res_time.shadow_model(src_crs)

        rec_crs = "EPSG:4326"
        mode = "combined"

        res = sm.run(
            grid=XYGrid(
                x=np.linspace(
                    11.99,
                    12.01,
                    100),
                y=np.linspace(
                    54.99,
                    55.01,
                    100),
                h=0),
            rec_crs=rec_crs,
            mode=mode)

        anim = res.sel().animate(show=True)

        res.plot(cmap="jet", norm=LogNorm())
        start = pd.Timestamp("2024-02-03 12:20:00", tz="Europe/Copenhagen")
        end = pd.Timestamp("2024-02-03 12:30:00", tz="Europe/Copenhagen")

        rec_x, rec_y = [12.015, 12.0], [54.995, 55.005]
        res = sm.run(grid=Points(x=rec_x, y=rec_y, h=[0, 0]), mode=mode)
        res.calendar()
        res.sel(time=slice('2024-01-01', '2024-01-02')).plot()


main()

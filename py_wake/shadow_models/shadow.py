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

import jax.numpy as jnp
from jax import jit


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
        rotor_offset=None,
        src_crs="EPSG:4326",
        elevation_function=lambda x, y: np.zeros(np.shape(x)),
    ):
        """
        Model for calculating shadow flicker from wind turbines.

        Parameters
        ----------
        src_x : array-like
            X coordinates of turbine tower centers
        src_y : array-like
            Y coordinates of turbine tower centers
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
        rotor_offset : float or array-like or None, optional
            Distance between tower center and rotor center in meters.
            If None, defaults to tower_diameter/2.
        elevation_function : callable, optional
            Function to calculate terrain elevation

        """
        self.elevation_function = elevation_function
        self.src_x, self.src_y = src_x, src_y
        if src_crs != "EPSG:4326":
            raise ValueError(
                "Only EPSG:4326 is currently supported for turbine positions"
            )
        self.src_crs = src_crs
        self.turbine_diameter = np.zeros_like(src_x) + turbine_diameter
        self.tower_diameter = np.zeros_like(src_x) + tower_diameter
        self.src_h = np.zeros_like(src_x) + src_h
        self.time = pd.DatetimeIndex(time)
        self.wind_dir_deg = np.asarray(wind_direction)

        self.rotor_offset = self.tower_diameter / \
            2 if rotor_offset is None else np.full_like(src_x, rotor_offset)

        self.wind_dir_rad = np.radians(self.wind_dir_deg)

        self.src_converter = CoordinateConverter(
            self.src_x, self.src_y, self.src_crs)
        self.src_z = self.elevation_function(
            self.src_x, self.src_y) + self.src_h

        if self.time.tz is None:
            self.time = self.time.tz_localize("UTC")

        if len(self.time) > 1:
            time_diffs = np.diff(self.time)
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

        self.turbine_dir_vector = np.column_stack(
            (
                -np.sin(self.wind_dir_rad),
                -np.cos(self.wind_dir_rad),
                np.zeros_like(self.wind_dir_rad),
            )
        )

        if np.any(self.src_h < self.turbine_diameter / 2):
            raise ValueError(
                "Rotor hub height cannot be less than half the rotor diameter!"
            )

        self.n_src = len(self.src_x)
        self.memory_warning_limit = 1  # GB

    @staticmethod
    @jit
    def _calculate_rotor_shadow_batch(
        lines_3d, wind_dir_batch, sun_vectors_batch, turbine_diameters
    ):

        sun_x, sun_y, sun_z = jnp.moveaxis(sun_vectors_batch, -1, 0)

        sun_z = jnp.maximum(sun_z, 0)

        wind_x = wind_dir_batch[:, 0]
        wind_y = wind_dir_batch[:, 1]
        wind_z = wind_dir_batch[:, 2]

        prec_x, prec_y, prec_z = jnp.moveaxis(lines_3d, -1, 0)

        wind_x_exp = wind_x[jnp.newaxis, jnp.newaxis, :]
        wind_y_exp = wind_y[jnp.newaxis, jnp.newaxis, :]
        wind_z_exp = wind_z[jnp.newaxis, jnp.newaxis, :]

        prec_dot_ntur = prec_x * wind_x_exp + prec_y * wind_y_exp + prec_z * wind_z_exp

        nsun_dot_ntur = sun_x * wind_x + sun_y * wind_y + sun_z * wind_z

        epsilon = jnp.finfo(nsun_dot_ntur.dtype).eps * 100
        nsun_dot_ntur = jnp.where(
            jnp.abs(nsun_dot_ntur) < epsilon,
            jnp.copysign(epsilon, nsun_dot_ntur),
            nsun_dot_ntur,
        )

        factor = prec_dot_ntur / nsun_dot_ntur[:, jnp.newaxis, :]

        sun_expanded = sun_vectors_batch[:, jnp.newaxis, :, :]
        p_star = lines_3d - factor[..., jnp.newaxis] * sun_expanded

        distance = jnp.linalg.norm(p_star, axis=-1)

        rotor_radii = turbine_diameters[:, jnp.newaxis, jnp.newaxis] / 2.0
        shadow_occurs = distance <= rotor_radii

        sun_above_horizon = sun_z > 0
        sun_above_expanded = sun_above_horizon[:, jnp.newaxis, :]
        result = shadow_occurs & sun_above_expanded

        return result

    @staticmethod
    @jit
    def _calculate_tower_shadow_batch(
        lines_3d, sun_vectors_batch, tower_diameters, tower_heights
    ):

        sun_x, sun_y, sun_z = jnp.moveaxis(sun_vectors_batch, -1, 0)

        sun_z_clipped = jnp.maximum(sun_z, 0)

        sun_xy_norm = jnp.where(
            jnp.sqrt(sun_x**2 + sun_y**2) < 1e-10, 1.0, jnp.sqrt(sun_x**2 + sun_y**2))
        ntur_x, ntur_y = sun_x / sun_xy_norm, sun_y / sun_xy_norm

        prec_x, prec_y, prec_z = jnp.moveaxis(lines_3d, -1, 0)

        prec_dot_ntur = (prec_x * ntur_x[:, jnp.newaxis, :] +
                         prec_y * ntur_y[:, jnp.newaxis, :])

        nsun_dot_ntur = sun_x * ntur_x + sun_y * ntur_y

        epsilon = jnp.finfo(nsun_dot_ntur.dtype).eps * 100
        nsun_dot_ntur_safe = jnp.where(
            jnp.abs(nsun_dot_ntur) < epsilon,
            jnp.copysign(epsilon, nsun_dot_ntur),
            nsun_dot_ntur,
        )

        factor = prec_dot_ntur / nsun_dot_ntur_safe[:, jnp.newaxis, :]

        sun_clipped = jnp.stack([sun_x, sun_y, sun_z_clipped], axis=-1)
        sun_expanded = sun_clipped[:, jnp.newaxis, :, :]

        p_star = lines_3d - factor[..., jnp.newaxis] * sun_expanded
        p_star_x, p_star_y, p_star_z = jnp.moveaxis(p_star, -1, 0)

        horizontal_distance = jnp.sqrt(p_star_x**2 + p_star_y**2)

        tower_half_heights = (
            tower_heights[:, jnp.newaxis, jnp.newaxis] / 2
        )  # (n_sources, 1, 1)
        tower_radii = (
            tower_diameters[:, jnp.newaxis, jnp.newaxis] / 2
        )  # (n_sources, 1, 1)

        vertical_distance = jnp.abs(p_star_z - tower_half_heights)

        in_horizontal_bounds = horizontal_distance <= tower_radii
        in_vertical_bounds = vertical_distance <= tower_half_heights

        sun_above_horizon = sun_z > 0
        sun_above_expanded = sun_above_horizon[
            :, jnp.newaxis, :
        ]  # (n_sources, 1, n_times)

        result = in_horizontal_bounds & in_vertical_bounds & sun_above_expanded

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
        turbine_batch_size: int = 10,
    ):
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

        wind_rad = self.wind_dir_rad
        rotor_dx = self.rotor_offset[:, None] * np.sin(wind_rad)[None, :]
        rotor_dy = self.rotor_offset[:, None] * np.cos(wind_rad)[None, :]

        src_x = src_x[:, None] + rotor_dx
        src_y = src_y[:, None] + rotor_dy

        n_turbines, n_receptors = src_x.shape[0], len(rec_x)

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
        all_src_coords = np.stack([src_x, src_y, np.broadcast_to(
            self.src_z[:, None], src_x.shape)], axis=-1)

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

        with tqdm(
            total=total_batches, desc="Processing shadow batches", disable=not verbose
        ) as pbar:
            for (
                (t_start, t_end),
                (r_start, r_end),
                (s_start, s_end),
            ) in itertools.product(time_batches, receptor_batches, turbine_batches):

                time_slice = slice(t_start, t_end)
                r_slice = slice(r_start, r_end)
                s_slice = slice(s_start, s_end)

                batch_wind_dir = wind_dir[time_slice]
                batch_sun_vectors = sun_vectors[:, time_slice]
                batch_rec_coords = all_rec_coords[r_slice]
                batch_src_coords = all_src_coords[s_slice, time_slice]

                batch_src_reshaped = batch_src_coords[:, np.newaxis, :, :]
                batch_rec_reshaped = batch_rec_coords[np.newaxis,
                                                      :, np.newaxis, :]
                batch_lines_3d = batch_src_reshaped - batch_rec_reshaped

                if (
                    mode.lower() in ["rotor", "both", "combined"] and
                    rotor_shadow is not None
                ):
                    rotor_shadow[s_slice, r_slice, time_slice] = (
                        self._calculate_rotor_shadow_batch(
                            batch_lines_3d,
                            batch_wind_dir,
                            batch_sun_vectors,
                            self.turbine_diameter,
                        )
                    )

                if (
                    mode.lower() in ["tower", "both", "combined"] and
                    tower_shadow is not None
                ):
                    tower_shadow[s_slice, r_slice, time_slice] = (
                        self._calculate_tower_shadow_batch(
                            batch_lines_3d,
                            batch_sun_vectors,
                            self.tower_diameter,
                            (
                                self.src_h[s_slice]
                                if hasattr(self.src_h, "__len__")
                                else self.src_h
                            ),
                        )
                    )

                pbar.update(1)
                pbar.set_description(
                    f"Processing: time {
                        t_start + 1}-{t_end}/{n_times}, "
                    f"receptors {
                        r_start + 1}-{r_end}/{n_receptors}, "
                    f"turbines {
                        s_start + 1}-{s_end}/{n_turbines}"
                )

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
                    size_gb:.2f} GB of memory.",
                RuntimeWarning,
            )

    def _get_grid(self, grid):
        if grid is None:

            def f(x, N=20, ext=0.1):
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

        This function determines whether to return a ShadowMap (for grid-based
        calculations) or a ShadowResult (for receptor-based calculations) based on
        the provided grid type.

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
            x_j, y_j, h_j, rec_crs, mode, verbose
        )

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
        self, rec_x, rec_y, rec_h, rec_crs, mode: str = "both", verbose: bool = True
    ):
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
            rec_x, rec_y, rec_z, self.turbine_dir_vector, sun_vectors, mode, verbose
        )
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
            tz="Europe/Copenhagen",
        )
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
            tower_diameter=np.array([100]),
        )

        x, y = [12, 11.99, 11.985], [55, 55.01, 54.99]
        f = [
            0.036,
            0.039,
            0.052,
            0.07,
            0.084,
            0.064,
            0.086,
            0.118,
            0.152,
            0.147,
            0.1,
            0.052,
        ]

        wds = np.linspace(0, 360, len(f), endpoint=False)
        ti = 0.1

        site = XRSite(
            ds=xr.Dataset(
                data_vars={"WS": 10, "P": ("wd", f), "TI": ti}, coords={"wd": wds}
            )
        )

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
                x=np.linspace(11.99, 12.01, 100), y=np.linspace(54.99, 55.01, 100), h=0
            ),
            rec_crs=rec_crs,
            mode=mode,
        )

        res.sel().animate(show=True)

        res.plot(cmap="jet", norm=LogNorm())

        rec_x, rec_y = [12.015, 12.0], [54.995, 55.005]
        res = sm.run(grid=Points(x=rec_x, y=rec_y, h=[0, 0]), mode=mode)
        res.calendar()
        res.sel(time=slice("2024-01-01", "2024-01-02")).plot()


main()

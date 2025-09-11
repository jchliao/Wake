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

from numba import njit, prange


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
        min_sun_elevation=0.0,
        max_distance=None,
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
        rotor_offset : float or array-like or None, optional
            Distance between tower center and rotor center in meters.
            If None, defaults to tower_diameter/2.
        elevation_function : callable, optional
            Function to calculate terrain elevation, by default returns zero
            elevation
        min_sun_elevation : float, optional
            Minimum sun elevation angle (in degrees) required for shadow calculation.
            Sun positions below this elevation will be ignored. Default is 0.0
            (horizon).
        max_distance : float or None, optional
            Maximum distance (in meters) from turbine center for shadow calculation.
            Receptors beyond this distance will not have shadows calculated.
            If None, all receptors will be processed. Default is None.
        """
        self.elevation_function = elevation_function
        self.min_sun_elevation = np.radians(min_sun_elevation)
        self.max_distance = max_distance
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
        self.rotor_offset = self.tower_diameter / \
            2 if rotor_offset is None else np.full_like(src_x, rotor_offset)
        self.src_h = np.zeros_like(src_x) + src_h
        self.time = pd.DatetimeIndex(time)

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
        self.wind_direction_angles = wind_direction
        self.wind_dir_rad = np.radians(self.wind_direction_angles)
        self.turbine_dir_vector = np.column_stack(
            (
                -np.sin(self.wind_dir_rad),
                -np.cos(self.wind_dir_rad),
                np.zeros_like(self.wind_dir_rad),
            )
        )
        self.src_z = elevation_function(src_x, src_y) + self.src_h

        if np.any(self.src_h < self.turbine_diameter / 2):
            raise ValueError(
                "Rotor hub height cannot be less than half the rotor diameter!"
            )

        self.n_src = len(src_x)
        self.memory_warning_limit = 2  # GB, maybe should not be hardcoded

    @staticmethod
    @njit(parallel=True,
          fastmath=True,
          cache=True,
          nogil=True,
          boundscheck=False)
    def _calculate_rotor_shadow_batch(
        lines_3d, wind_dir_batch, sun_vectors_batch, turbine_diameters,
        rotor_offsets=None, wind_dir_rad_batch=None, min_sun_elevation=0.0
    ):
        """
        Numba implementation of rotor shadow calculation with optional rotor offset.

        Parameters:
        - lines_3d: (n_src, n_rec, 3) array of line vectors
        - wind_dir_batch: (n_times, 3) wind direction vectors
        - sun_vectors_batch: (n_times, 3) sun vectors
        - turbine_diameters: (n_src,) turbine diameters
        - rotor_offsets: (n_src,) rotor offset distances (optional)
        - wind_dir_rad_batch: (n_times,) wind direction angles in radians (optional)
        - min_sun_elevation: float, minimum sun elevation angle in radians (optional, converted from degrees in __init__)

        Returns:
        - result: (n_src, n_rec, n_times) boolean shadow mask
        """
        n_src, n_rec, _ = lines_3d.shape
        n_times = min(len(wind_dir_batch), len(sun_vectors_batch))
        if wind_dir_rad_batch is not None:
            n_times = min(n_times, len(wind_dir_rad_batch))

        sun_x = sun_vectors_batch[:, 0]
        sun_y = sun_vectors_batch[:, 1]
        sun_z = sun_vectors_batch[:, 2]

        wind_x = wind_dir_batch[:, 0]
        wind_y = wind_dir_batch[:, 1]
        wind_z = wind_dir_batch[:, 2]

        result = np.zeros((n_src, n_rec, n_times), dtype=np.bool_)

        rotor_radii_sq = (turbine_diameters / 2.0) ** 2

        for t in prange(n_times):
            if sun_z[t] <= min_sun_elevation:
                continue  # Sun below minimum elevation

            sun_x_t = sun_x[t]
            sun_y_t = sun_y[t]
            sun_z_t = sun_z[t]
            wind_x_t = wind_x[t]
            wind_y_t = wind_y[t]
            wind_z_t = wind_z[t]

            sun_dot_wind = sun_x_t * wind_x_t + sun_y_t * wind_y_t + sun_z_t * wind_z_t

            if np.abs(sun_dot_wind) < 1e-10:
                sun_dot_wind = 1e-10 if sun_dot_wind >= 0.0 else -1e-10

            sun_vec_x = sun_x_t
            sun_vec_y = sun_y_t
            sun_vec_z = sun_z_t

            for s in range(n_src):
                if rotor_offsets is not None and wind_dir_rad_batch is not None:
                    offset_x = rotor_offsets[s] * np.sin(wind_dir_rad_batch[t])
                    offset_y = rotor_offsets[s] * np.cos(wind_dir_rad_batch[t])
                    src_pos = lines_3d[s, :, :] + \
                        np.array([offset_x, offset_y, 0.0])
                else:
                    src_pos = lines_3d[s, :, :]

                radius_sq = rotor_radii_sq[s]

                for r in range(n_rec):
                    line_x = -src_pos[r, 0]
                    line_y = -src_pos[r, 1]
                    line_z = -src_pos[r, 2]

                    wind_dot_line = wind_x_t * line_x + wind_y_t * line_y + wind_z_t * line_z

                    factor = wind_dot_line / sun_dot_wind

                    inter_x = line_x - factor * sun_vec_x
                    inter_y = line_y - factor * sun_vec_y
                    inter_z = line_z - factor * sun_vec_z

                    distance_sq = inter_x * inter_x + inter_y * inter_y + inter_z * inter_z
                    result[s, r, t] = distance_sq <= radius_sq

        return result

    @staticmethod
    @njit(parallel=True,
          fastmath=True,
          cache=True,
          nogil=True,
          boundscheck=False)
    def _calculate_tower_shadow_batch(
        lines_3d, sun_vectors_batch, tower_diameters, tower_heights, min_sun_elevation=0.0
    ):
        """
        Numba implementation of tower shadow calculation.

        Parameters:
        - lines_3d: (n_src, n_rec, 3) array of line vectors
        - sun_vectors_batch: (n_times, 3) sun vectors
        - tower_diameters: (n_src,) tower diameters
        - tower_heights: (n_src,) tower heights
        - min_sun_elevation: float, minimum sun elevation angle in radians (optional, converted from degrees in __init__)

        Returns:
        - result: (n_src, n_rec, n_times) boolean shadow mask
        """
        n_src, n_rec, _ = lines_3d.shape
        n_times = len(sun_vectors_batch)

        sun_x = sun_vectors_batch[:, 0]
        sun_y = sun_vectors_batch[:, 1]
        sun_z = sun_vectors_batch[:, 2]

        result = np.zeros((n_src, n_rec, n_times), dtype=np.bool_)

        tower_radii_sq = (tower_diameters / 2.0) ** 2
        tower_half_heights = tower_heights / 2.0

        for t in prange(n_times):
            if sun_z[t] <= min_sun_elevation:
                continue  # Sun below minimum elevation

            sun_xy_norm = np.sqrt(sun_x[t]**2 + sun_y[t]**2)
            if sun_xy_norm < 1e-10:
                sun_xy_norm = 1.0

            ntur_x = sun_x[t] / sun_xy_norm
            ntur_y = sun_y[t] / sun_xy_norm
            ntur_z = 0.0

            sun_dot_wind = sun_x[t] * ntur_x + \
                sun_y[t] * ntur_y + sun_z[t] * ntur_z

            if np.abs(sun_dot_wind) < 1e-10:
                sun_dot_wind = 1e-10 if sun_dot_wind >= 0.0 else -1e-10

            sun_vec_x = sun_x[t]
            sun_vec_y = sun_y[t]
            sun_vec_z = sun_z[t]

            for s in range(n_src):
                radius_sq = tower_radii_sq[s]
                half_height = tower_half_heights[s]

                for r in range(n_rec):
                    line_x = lines_3d[s, r, 0]
                    line_y = lines_3d[s, r, 1]
                    line_z = lines_3d[s, r, 2]

                    wind_dot_line = ntur_x * line_x + ntur_y * line_y + ntur_z * line_z

                    factor = wind_dot_line / sun_dot_wind

                    inter_x = line_x - factor * sun_vec_x
                    inter_y = line_y - factor * sun_vec_y
                    inter_z = line_z - factor * sun_vec_z

                    horizontal_dist_sq = inter_x * inter_x + inter_y * inter_y
                    in_horizontal = horizontal_dist_sq <= radius_sq
                    in_vertical = abs(inter_z - half_height) <= half_height

                    receptor_horizontal_dist_sq = line_x * line_x + line_y * line_y
                    receptor_in_tower = (
                        receptor_horizontal_dist_sq <= radius_sq) and (
                        abs(line_z) <= half_height)

                    if receptor_in_tower:
                        result[s, r, t] = True
                    else:
                        result[s, r, t] = in_horizontal and in_vertical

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
        time_batch_size: int = 2000,
        receptor_batch_size: int = 10000,
        turbine_batch_size: int = 20,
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

        src_x, src_y, _, _ = self.src_converter.to_utm()
        n_turbines = len(src_x)
        sun_vectors = np.asarray(sun_vectors)
        if sun_vectors.shape[-1] != 3:
            raise ValueError(
                "sun_vectors must have last dimension of size 3 (x, y, z)")
        if sun_vectors.ndim == 2:
            # (n_times, 3) -> broadcast to (n_src, n_times, 3)
            n_times = sun_vectors.shape[0]
            sun_vectors = np.broadcast_to(
                sun_vectors[np.newaxis, :, :], (n_turbines, n_times, 3)
            )
        elif sun_vectors.ndim == 3:
            # (n_src, n_times, 3)
            n_times = sun_vectors.shape[1]
        else:
            raise ValueError(
                "sun_vectors must be 2D (n_times,3) or 3D (n_src,n_times,3)")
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

        if self.max_distance is not None:
            distances = np.sqrt((rec_x[:, None] - src_x[None, :])**2 +
                                (rec_y[:, None] - src_y[None, :])**2)
            within_distance = np.any(distances <= self.max_distance, axis=1)
            receptor_mask = within_distance
            original_indices = np.arange(n_receptors)[receptor_mask]
            filtered_rec_coords = all_rec_coords[receptor_mask]
            filtered_n_receptors = len(filtered_rec_coords)
        else:
            receptor_mask = np.ones(n_receptors, dtype=bool)
            original_indices = np.arange(n_receptors)
            filtered_rec_coords = all_rec_coords
            filtered_n_receptors = n_receptors

        time_batches = [
            (t, min(t + time_batch_size, n_times))
            for t in range(0, n_times, time_batch_size)
        ]
        receptor_batches = [
            (r, min(r + receptor_batch_size, filtered_n_receptors))
            for r in range(0, filtered_n_receptors, receptor_batch_size)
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
                # (n_src_batch, n_times_batch, 3)
                batch_sun_vectors_per_src = sun_vectors[s_slice, time_slice, :]
                batch_rec_coords = filtered_rec_coords[r_slice]
                batch_src_coords = all_src_coords[s_slice]

                batch_src_reshaped = batch_src_coords.reshape(-1, 1, 3)
                batch_rec_reshaped = batch_rec_coords.reshape(1, -1, 3)
                batch_lines_3d = batch_src_reshaped - batch_rec_reshaped

                if (
                    mode.lower() in ["rotor", "both", "combined"] and
                    rotor_shadow is not None
                ):
                    for idx_s in range(s_end - s_start):
                        result = self._calculate_rotor_shadow_batch(
                            batch_lines_3d[idx_s:idx_s + 1, :, :],
                            batch_wind_dir,
                            batch_sun_vectors_per_src[idx_s],
                            self.turbine_diameter[s_start +
                                                  idx_s:s_start + idx_s + 1],
                            self.rotor_offset[s_start +
                                              idx_s:s_start + idx_s + 1],
                            self.wind_dir_rad[time_slice],
                            self.min_sun_elevation,
                        )
                        # Map results back to original receptor indices
                        original_receptor_indices = original_indices[r_slice]
                        rotor_shadow[s_start + idx_s,
                                     original_receptor_indices,
                                     time_slice] = result[0]

                if (
                    mode.lower() in ["tower", "both", "combined"] and
                    tower_shadow is not None
                ):
                    for idx_s in range(s_end - s_start):
                        result_t = self._calculate_tower_shadow_batch(
                            batch_lines_3d[idx_s:idx_s + 1, :, :],
                            batch_sun_vectors_per_src[idx_s],
                            self.tower_diameter[s_start +
                                                idx_s:s_start + idx_s + 1],
                            (
                                self.src_h[s_start + idx_s:s_start + idx_s + 1]
                                if hasattr(self.src_h, "__len__")
                                else self.src_h
                            ),
                            self.min_sun_elevation,
                        )
                        # Map results back to original receptor indices
                        original_receptor_indices = original_indices[r_start:r_end]
                        tower_shadow[s_start + idx_s,
                                     original_receptor_indices,
                                     time_slice] = result_t[0]

                pbar.update(1)
                desc = (
                    f"Processing: time {t_start + 1}-{t_end}/{n_times}, "
                    f"receptors {r_start + 1}-{r_end}/{filtered_n_receptors}, "
                    f"turbines {s_start + 1}-{s_end}/{n_turbines}"
                )
                pbar.set_description(desc)

        new_shape = (n_turbines,) + original_shape + (n_times,)
        if rotor_shadow is not None:
            rotor_shadow = rotor_shadow.reshape(new_shape)
        if tower_shadow is not None:
            tower_shadow = tower_shadow.reshape(new_shape)

        return rotor_shadow, tower_shadow

    def result_size_check(self, n_times, n_turbines, n_receptors, mode):
        array_size = n_turbines * n_receptors * \
            n_times * np.dtype(np.bool_).itemsize
        n_arrays = 2 if mode in ("both", "combined") else 1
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

            coords = {
                "wt": np.arange(n_turbines),
                "rec": np.arange(n_receptors),
                "time": self.time,
            }

            # Determine original shape from grid
            if hasattr(grid, 'x') and hasattr(grid, 'y'):
                if hasattr(grid.x, 'shape'):
                    original_shape = grid.x.shape
                else:
                    original_shape = (len(grid.x),)
            else:
                original_shape = (len(x_j),)

            rec_x_reshaped = np.array(x_j).reshape(original_shape)
            rec_y_reshaped = np.array(y_j).reshape(original_shape)

            if mode == "combined":
                data_vars = {
                    "Combined shadow": (("wt", "rec", "time"), rotor_shadow | tower_shadow),
                    "src_x": ("wt", self.src_x),
                    "src_y": ("wt", self.src_y),
                    "src_h": ("wt", self.src_h),
                    "rec_x": rec_x_reshaped,
                    "rec_y": rec_y_reshaped,
                    "turbine_diameter": ("wt", self.turbine_diameter),
                    "tower_diameter": ("wt", self.tower_diameter),
                }
            else:
                data_vars = {
                    "src_x": ("wt", self.src_x),
                    "src_y": ("wt", self.src_y),
                    "src_h": ("wt", self.src_h),
                    "rec_x": rec_x_reshaped,
                    "rec_y": rec_y_reshaped,
                    "turbine_diameter": ("wt", self.turbine_diameter),
                    "tower_diameter": ("wt", self.tower_diameter),
                }
                if mode in ["rotor", "both"]:
                    data_vars["Rotor shadow"] = (
                        ("wt", "rec", "time"), rotor_shadow)
                if mode in ["tower", "both"]:
                    data_vars["Tower shadow"] = (
                        ("wt", "rec", "time"), tower_shadow)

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
        # Compute sun vectors per turbine: (n_src, n_times, 3)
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
            mode=mode,
        )

        res.sel().animate(show=True)

        res.plot(cmap="jet", norm=LogNorm())

        rec_x, rec_y = [12.015, 12.0], [54.995, 55.005]
        res = sm.run(grid=Points(x=rec_x, y=rec_y, h=[0, 0]), mode=mode)
        res.calendar()
        res.sel(time=slice("2024-01-01", "2024-01-02")).plot()


main()

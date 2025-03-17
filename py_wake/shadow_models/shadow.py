import matplotlib
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.animation import FuncAnimation
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize, to_rgba
from tqdm import tqdm

from py_wake.flow_map import Grid, HorizontalGrid
from py_wake.shadow_models.suncalc import solar_position
from py_wake.shadow_models.utm_converter import CoordinateConverter

try:
    from numba import jit, prange
    is_numba_available = True
except ImportError:
    import warnings
    warnings.warn("Numba not available. Using slower NumPy implementations.", RuntimeWarning)
    is_numba_available = False

class ShadowModel:
    def __init__(self, src_x, src_y, src_h, src_crs,
                 turbine_diameter, tower_diameter, time, wind_direction,
                 elevation_function=lambda x, y: np.zeros(np.shape(x))):
        self.elevation_function = elevation_function
        self.src_x, self.src_y = src_x, src_y
        self.src_crs = src_crs
        self.src_converter = CoordinateConverter(self.src_x, self.src_y, self.src_crs)
        self.turbine_diameter = np.zeros_like(src_x) + turbine_diameter
        self.tower_diameter = np.zeros_like(src_x) + tower_diameter
        self.src_h = np.zeros_like(src_x) + src_h
        self.time = time

        time_diffs = np.diff(time)
        if not np.all(time_diffs == time_diffs[0]):  # All samples are consistent
            raise ValueError("Inconsistent sampling rate detected in time series")
        try:
            # Try pandas method first (works for Timedelta objects)
            seconds = time_diffs[0].total_seconds()
        except AttributeError:
            # Fall back to numpy method for numpy.timedelta64
            seconds = time_diffs[0].astype('timedelta64[s]').astype(float)

        self.freq = 3600 / seconds
        self.wind_direction = wind_direction
        self.wind_direction_vector =  np.column_stack((np.cos(np.radians(self.wind_direction)), np.sin(np.radians(self.wind_direction)), np.zeros_like(self.wind_direction)))
        self.src_z = elevation_function(src_x, src_y) + self.src_h
        
        if np.any(self.src_h < self.tower_diameter/2):
            raise ValueError("Rotor hub height cannot be less than half the rotor diameter!")
        
        self.n_src = len(src_x)
        self.use_numba = is_numba_available
    
    @staticmethod
    def _calculate_rotor_shadow_batch_numpy(lines_3d, batch_wind_dir, batch_sun_vectors, src_D):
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
    @jit(nopython = True, parallel=True)
    def _calculate_rotor_shadow_batch_numba(lines_3d, wind_dir_batch, sun_vectors_batch, src_D):
        n_sources, n_receivers, _ = lines_3d.shape
        n_times = sun_vectors_batch.shape[1]
        result = np.zeros((n_receivers, n_times), dtype=np.bool_)  
        radii_squared = (src_D / 2.0)  ** 2
        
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
                        result[i, t] = True  
                        break

        return result

    @staticmethod
    def _calculate_tower_shadow_batch_numpy(lines_3d, sun_vectors_batch, tower_diameter):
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
    @jit(nopython=True, parallel=True)
    def _calculate_tower_shadow_batch_numba(lines_3d, sun_vectors_batch, tower_diameter):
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
                      mode : str = "both", batch_size: int = 1000):
        original_shape = rec_x.shape
        rec_x, rec_y, rec_z = map(np.ravel, (rec_x, rec_y, rec_z))
        
        n_times = sun_vectors.shape[1]
        n_batches = (n_times + batch_size - 1) // batch_size
        
        src_x, src_y, _ = self.src_converter.to_utm()
        src_coords = np.column_stack((src_x, src_y, self.src_z))[:, np.newaxis, :]
        rec_coords = np.column_stack((rec_x, rec_y, rec_z))[np.newaxis, :, :]
        lines_3d = src_coords - rec_coords
        
        rotor_shadow = np.zeros((len(rec_x), n_times), dtype=np.bool_)
        tower_shadow = np.zeros((len(rec_x), n_times), dtype=np.bool_)

        with tqdm(total=n_batches, desc="Processing time steps") as pbar:
            for batch_start in range(0, n_times, batch_size):
                batch_end = min(batch_start + batch_size, n_times)
                
                if mode.lower() == "rotor":
                    rotor_shadow_batch = (
                        self._calculate_rotor_shadow_batch_numba if self.use_numba 
                        else self._calculate_rotor_shadow_batch_numpy
                    )(
                        lines_3d,
                        wind_dir[batch_start:batch_end],
                        sun_vectors[:, batch_start:batch_end],
                        self.turbine_diameter
                        )
                    tower_shadow_batch = 0
                
                elif mode.lower() == "tower":
                    tower_shadow_batch = (
                        self._calculate_tower_shadow_batch_numba if self.use_numba 
                        else self._calculate_tower_shadow_batch_numpy
                    )(
                        lines_3d,
                        sun_vectors[:, batch_start:batch_end],
                        self.tower_diameter
                    )
                    rotor_shadow_batch = 0
                    
                elif mode.lower() == "both":
                    rotor_shadow_batch = (
                        self._calculate_rotor_shadow_batch_numba if self.use_numba 
                        else self._calculate_rotor_shadow_batch_numpy
                    )(
                        lines_3d,
                        wind_dir[batch_start:batch_end],
                        sun_vectors[:, batch_start:batch_end],
                        self.turbine_diameter
                        )
                    
                    tower_shadow_batch = (
                        self._calculate_tower_shadow_batch_numba if self.use_numba 
                        else self._calculate_tower_shadow_batch_numpy
                    )(
                        lines_3d,
                        sun_vectors[:, batch_start:batch_end],
                        self.tower_diameter
                    )
                else:
                    raise ValueError("Invalid mode. Choose from 'rotor', 'tower', 'both'")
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
        
    def plot_shadow(self, rec_crs="EPSG:4326", mode="both", grid=None, time_range=None, 
                norm=None, cmap="viridis", figsize=(10, 8), title="Shadow Map",
                show=True, colorbar_label="Shadow Hours", save_path=None,
                source_style=None):
        """
        Plot the accumulated shadow hours on a map.
        
        Parameters
        ----------
        rec_crs : str, default "EPSG:4326"
            Coordinate reference system for the output map [[1]].
            Common options include:
            - "EPSG:4326": WGS84 geographic coordinates (latitude/longitude)
            - "EPSG:3857": Web Mercator projection (most web maps)
        mode : str, default "both"
            Shadow calculation mode: "rotor", "tower", or "both".
        grid : Grid object, optional
            Grid specification for shadow calculation. If None, uses default grid.
        time_range : tuple(timestamp, timestamp), optional
            Start and end time for shadow calculation.
        norm : matplotlib.colors.Normalize, optional
            Normalization for the colormap. If None, uses linear normalization.
        cmap : str or matplotlib.colors.Colormap, default "viridis"
            Colormap to use for shadow hours visualization.
        figsize : tuple(float, float), default (10, 8)
            Figure size in inches (width, height).
        title : str, default "Shadow Map"
            Title for the plot.
        show : bool, default True
            Whether to show the plot immediately.
        colorbar_label : str, default "Shadow Hours per Day"
            Label for the colorbar.
        save_path : str, optional
            If provided, saves the figure to this path.
        source_style : dict, optional
            Dictionary of style parameters for source markers.
            Example: {'color': 'red', 's': 100, 'marker': '*', 'label': 'Turbines'}
            
        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure object containing the plot.
        ax : matplotlib.axes.Axes
            The axes object containing the plot.
        """

        smap = self.shadow_map(rec_crs, mode, grid)
        
        if time_range is not None:
            start_time, end_time = time_range
            smap = smap.sel(time=slice(start_time, end_time))
            if len(smap.time) == 0:
                raise ValueError("No data points found in the specified time range")
        

        shadow_hours = np.sum(np.maximum(smap["Rotor shadow"], smap["Tower shadow"]), axis=-1) / self.freq
        
        fig, ax = plt.subplots(figsize=figsize)
        
        if norm is None:
            norm = Normalize(vmin=0, vmax=np.max(shadow_hours.values))
        
        cf = ax.pcolormesh(smap.x, smap.y, shadow_hours.values, 
                        cmap=cmap, norm=norm, shading='nearest')
        
        cbar = plt.colorbar(cf, ax=ax, label=colorbar_label)
        
        default_style = {'color': 'k', 's': 50, 'marker': 'x', 'label': 'Source'}
        if source_style is not None:
            default_style.update(source_style)
        
        ax.scatter(self.src_x, self.src_y, **default_style)
        
        ax.set(xlabel="X", 
            ylabel="Y",
            title=title,
            aspect = "equal")
        
        ax.legend()
        plt.tight_layout()
        
        if save_path:
            try:
                plt.savefig(save_path, bbox_inches='tight', dpi=300)
                print(f"Figure saved to {save_path}")
            except Exception as e:
                print(f"Error saving figure: {e}")
        
        if show:
            plt.show()
        
        return fig, ax


    def animate_shadow(self, fig=None, ax=None, rec_crs="EPSG:4326", mode="both", grid=None, 
                    time_range=None, step=1, interval=100, save_path=None, 
                    custom_colors=None, title="Shadow Animation", legend_position='bottom'):
        """
        Generate and optionally save animations of shadow movement over time.
        
        Parameters:
        -----------
        fig : matplotlib.figure.Figure, optional
            Pre-existing figure to use for animation. If None, a new figure will be created.
        ax : matplotlib.axes.Axes, optional
            Pre-existing axes to use for animation. If None, new axes will be created.
        rec_crs : str, default "EPSG:4326"
            Coordinate reference system for the output map.
        mode : str, default "both"
            Shadow calculation mode: "rotor", "tower", or "both".
        grid : Grid object, optional
            Grid specification for shadow calculation. If None, uses the default grid.
        time_range : tuple(timestamp, timestamp), optional
            Start and end time for the animation. If None, uses the entire available time series.
        step : int, default 1
            Step size for time series sampling. Higher values reduce frame count.
        interval : int, default 100
            Interval between animation frames in milliseconds.
        save_path : str, optional
            Path to save the animation. File extension determines format (.mp4, .gif, etc.).
        custom_colors : list of RGBA tuples, optional
            Custom colors for [no shadow, rotor shadow, tower shadow, overlapping shadow].
        title : str, default "Shadow Animation"
            Title for the animation plot.
        legend_position : str, default 'bottom'
            Position for the legend: 'bottom', 'right', or 'none' to hide.
            
        Returns:
        --------
        matplotlib.animation.FuncAnimation
            Animation object that must be stored in a variable to prevent garbage collection.
        """
        smap = self.shadow_map(rec_crs, mode, grid)
        
        if time_range is not None:
            start_time, end_time = time_range
            times = smap.time.sel(time=slice(start_time, end_time)).values[::step]
            if len(times) == 0:
                raise ValueError("No time points found in the specified time range")
        else:
            times = smap.time.values[::step]
        
        if fig is None and ax is None:
            fig, ax = plt.subplots(figsize=(12, 8))
        elif fig is None or ax is None:
            raise ValueError("Both fig and ax must be provided or neither")
        
        if custom_colors is None:
            colors = [
                (0, 0, 0, 0),        # Transparent for no shadow
                (1, 0, 0, 0.7),      # Red for rotor shadow
                (0, 0, 1, 0.7),      # Blue for tower shadow
                (0.5, 0, 0.5, 0.7)   # Purple for overlapping shadow
            ]
        else:
            colors = custom_colors
        
        cmap = ListedColormap(colors)
        bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
        norm = BoundaryNorm(bounds, cmap.N)
        
        # Create patches for legend
        legend_patches = [
            plt.Rectangle((0, 0), 1, 1, fc=colors[1], ec='none', label='Rotor shadow'),
            plt.Rectangle((0, 0), 1, 1, fc=colors[2], ec='none', label='Tower shadow'),
            plt.Rectangle((0, 0), 1, 1, fc=colors[3], ec='none', label='Overlapping shadow')
        ]
        
        sources = ax.scatter(self.src_x, self.src_y, color="k", label='Sources', marker = "2", s = 50)
        
        timestamp = ax.text(0.02, 0.98, '', transform=ax.transAxes, 
                        verticalalignment='top', fontsize=10, 
                        bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
        
        existing_handles, existing_labels = ax.get_legend_handles_labels()
        legend_elements = legend_patches + existing_handles
        legend_labels = ['Rotor shadow', 'Tower shadow', 'Overlapping shadow'] + existing_labels
        
        if legend_position != 'none':
            if legend_position == 'bottom':
                ax.legend(
                    legend_elements, legend_labels,
                    loc='upper center', bbox_to_anchor=(0.5, -0.12),
                    ncol=min(len(legend_elements), 5)
                )
            elif legend_position == 'right':
                ax.legend(
                    legend_elements, legend_labels,
                    loc='center left', bbox_to_anchor=(1.02, 0.5)
                )
        
        x, y = smap.x.values, smap.y.values
        template = smap['Rotor shadow'].isel(time=0).squeeze().values
        shadow_data = np.zeros_like(template, dtype=int)
        
        mesh = ax.pcolormesh(x, y, shadow_data, cmap=cmap, norm=norm, shading='nearest')
        
        ax.set(
            xlim=(x.min(), x.max()), 
            ylim=(y.min(), y.max()),
            xlabel="X",
            ylabel="Y",
            title=title
        )
        ax.grid(alpha=0.3)
        
        def update(frame):
            """Update function for animation frames"""
            rotor = smap['Rotor shadow'].sel(time=times[frame]).squeeze().values
            tower = smap['Tower shadow'].sel(time=times[frame]).squeeze().values
            
            shadow_data = np.zeros_like(rotor, dtype=int)
            shadow_data[np.logical_and(rotor, ~tower)] = 1    # Rotor only
            shadow_data[np.logical_and(tower, ~rotor)] = 2    # Tower only
            shadow_data[np.logical_and(rotor, tower)] = 3     # Both shadows
            
            mesh.set_array(shadow_data.ravel())
            time_str = pd.to_datetime(str(times[frame])).strftime('%Y-%m-%d %H:%M:%S %Z')
            timestamp.set_text(f"Time: {time_str}")
            
            return mesh, timestamp
        
        plt.tight_layout()
        anim = FuncAnimation(
            fig, update, frames=len(times), interval=interval, blit=True
        )
        
        if save_path:
            writer = 'pillow' if save_path.endswith(('.gif', '.png')) else 'ffmpeg'
            try:
                anim.save(save_path, writer=writer)
                print(f"Animation saved to {save_path}")
            except Exception as e:
                print(f"Error saving animation: {e}")

        plt.close(fig)
        return anim

    def shadow_calendar(self, rec_x, rec_y, rec_h=0, rec_crs="EPSG:4326", mode="both", time_range=None,
                    hour_range=None, figsize=(12, 8), title="Shadow Calendar", save_path=None,
                    receptor_labels=None):
        """
        Create a calendar visualization of shadow events at specified locations.
        
        Parameters:
        -----------
        rec_x, rec_y : float or array_like
            Receptor coordinates in rec_crs coordinate system
        rec_h : float or array_like, default 0
            Height of receptors in meters
        rec_crs : str, default "EPSG:4326"
            Coordinate reference system of receptor coordinates
        mode : str, default "both"
            Shadow type to display: "rotor", "tower", or "both"
        time_range : tuple of (start_time, end_time) or None
            Optional time range to limit the visualization (as strings or timestamps)
        hour_range : tuple of (start_hour, end_hour) or None
            Custom hour range to display (e.g., (6, 18) for daylight hours)
        figsize : tuple of (width, height), default (12, 8)
            Figure dimensions in inches
        title : str, default "Shadow Calendar"
            Title for the plot
        save_path : str or None
            If provided, save the figure to this path
        receptor_labels : list of str or None
            Custom labels for each receptor point (must match number of receptors)
            
        Returns:
        --------
        fig, ax : matplotlib Figure and Axes objects
        """
        # Calculate shadow data
        rotor_shadow, tower_shadow = self.__call__(
            rec_x=rec_x, rec_y=rec_y, rec_h=rec_h, rec_crs=rec_crs, mode=mode
        )

        # Process time range
        if time_range is not None:
            if isinstance(time_range[0], str):
                time_range = (pd.Timestamp(time_range[0]), pd.Timestamp(time_range[1]))
            times = pd.to_datetime(self.time.sel(time=slice(*time_range)))
        else:
            times = pd.to_datetime(self.time)
        
        # Extract dates and times
        dates = times.date
        times_of_day = times.time
        unique_dates = np.unique(dates)
        
        # Set up hour range
        if hour_range is not None:
            start_hour, end_hour = hour_range
            minutes_per_day = (end_hour - start_hour) * 60
            minute_offset = start_hour * 60
        else:
            start_hour, end_hour = 0, 24
            minutes_per_day = 1440
            minute_offset = 0
        
        # Determine number of points
        n_points = 1 if np.isscalar(rec_x) else len(np.atleast_1d(rec_x))
        
        # Validate receptor labels
        if receptor_labels is not None:
            if len(receptor_labels) != n_points:
                warnings.warn(f"Number of receptor_labels ({len(receptor_labels)}) does not match number of receptors ({n_points}). Using default labels.")
                receptor_labels = None
        
        # Set up figure
        fig, ax = plt.subplots(figsize=figsize)
        
        # Define color palette
        base_colors = ['red', 'blue', 'green', 'orange', 'purple', 
                    'brown', 'pink', 'gray', 'olive', 'cyan']
        legend_patches = []
        
        # Plot shadows for each point
        for i in range(n_points):
            shadow_2d = np.full((minutes_per_day, len(unique_dates)), np.nan)
            
            for idx, (date, time) in enumerate(zip(dates, times_of_day)):
                x_index = np.where(unique_dates == date)[0][0]
                minute = time.hour * 60 + time.minute - minute_offset
                
                # Skip if outside our hour range
                if minute < 0 or minute >= minutes_per_day:
                    continue
                    
                if rotor_shadow[i, idx] and tower_shadow[i, idx]:
                    shadow_2d[minute, x_index] = 3  # Both
                elif rotor_shadow[i, idx]:
                    shadow_2d[minute, x_index] = 1  # Rotor only
                elif tower_shadow[i, idx]:
                    shadow_2d[minute, x_index] = 2  # Tower only

            # Create color map
            base_rgba = to_rgba(base_colors[i % len(base_colors)])
            cmap = ListedColormap([
                (0, 0, 0, 0),               # Transparent for no shadow
                (*base_rgba[:3], 0.2),      # Light for rotor shadow
                (*base_rgba[:3], 0.55),     # Medium for tower shadow
                (*base_rgba[:3], 1.0)       # Dark for both
            ])

            # Plot the shadow data
            x = mdates.date2num(pd.to_datetime(unique_dates))
            y = np.arange(minutes_per_day)
            X, Y = np.meshgrid(x, y)
            ax.pcolormesh(X, Y, shadow_2d, cmap=cmap, shading='nearest', vmin=0, vmax=3)

            # Add legend items for this point with custom label if available
            if receptor_labels is not None:
                point_name = receptor_labels[i]
            else:
                point_name = f"Point {i+1}" if n_points > 1 else "Location"
                
            legend_patches.extend([
                mpatches.Patch(color=(*base_rgba[:3], 1.0), label=f'{point_name} (Both)'),
                mpatches.Patch(color=(*base_rgba[:3], 0.55), label=f'{point_name} (Tower)'),
                mpatches.Patch(color=(*base_rgba[:3], 0.2), label=f'{point_name} (Rotor)')
            ])

        # Calculate optimal number of legend columns based on number of items
        legend_ncol = min(max(3, n_points), len(legend_patches) // 3 + (1 if len(legend_patches) % 3 else 0))
        
        # Always position legend below the plot
        ax.legend(handles=legend_patches, 
                loc='upper center',
                bbox_to_anchor=(0.5, -0.15),
                ncol=legend_ncol)

        # Configure x-axis (dates) format based on time range
        date_range = (pd.to_datetime(unique_dates[-1]) - pd.to_datetime(unique_dates[0])).days
        
        if date_range <= 7:
            ax.xaxis.set_major_locator(mdates.DayLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
            ax.xaxis.set_minor_locator(mdates.HourLocator(interval=6))
        elif date_range <= 60:
            ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
            ax.xaxis.set_minor_locator(mdates.DayLocator())
        elif date_range <= 365:
            ax.xaxis.set_major_locator(mdates.MonthLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
            ax.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
        else:
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
            ax.xaxis.set_minor_locator(mdates.MonthLocator())
        
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

        # Configure y-axis (time of day)
        hour_interval = 2 if minutes_per_day > 480 else 1
        ax.set_ylim(0, minutes_per_day)
        ax.set_yticks(np.arange(0, minutes_per_day + 1, hour_interval * 60))
        
        # Create hour labels
        hour_labels = []
        for h in range(start_hour, end_hour + 1, hour_interval):
            if h < 24:
                hour_labels.append(f'{h:02d}:00')
            else:
                hour_labels.append(f'{h-24:02d}:00')
        
        ax.set_yticklabels(hour_labels)

        # Add labels and grid
        ax.set_xlabel('Date')
        ax.set_ylabel('Time of Day')
        ax.set_title(title)
        plt.grid(True, linestyle=':', alpha=0.7)
        
        # Add extra bottom margin to accommodate the legend
        plt.tight_layout(rect=[0, 0.05, 1, 0.95])

        # Make figure background transparent
        fig.patch.set_alpha(0)
        ax.patch.set_alpha(0)
        
        # Save if path provided
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            
        return fig, ax


        
        
        # def shadow_calendar(self, rec_x, rec_y, rec_h=0, rec_crs="EPSG:4326", mode="both", time_range=None):
        #     rotor_shadow, tower_shadow = self.__call__(
        #         rec_x=rec_x, rec_y=rec_y, rec_h=rec_h, rec_crs=rec_crs, mode=mode
        #     )

        #     times = (pd.to_datetime(self.time.sel(time=slice(*time_range))) 
        #             if time_range else pd.to_datetime(self.time))
            
        #     dates = times.date
        #     times_of_day = times.time
        #     unique_dates = np.unique(dates)
        #     n_series = rotor_shadow.shape[0]
            
        #     fig, ax = plt.subplots(figsize=(12, 8))
            
        #     base_colors = ['red', 'blue', 'green', 'orange', 'purple', 
        #                 'brown', 'pink', 'gray', 'olive', 'cyan']
        #     legend_patches = []
            
        #     for i in range(n_series):
        #         shadow_2d = np.full((1440, len(unique_dates)), np.nan)
                
        #         for idx, (date, time) in enumerate(zip(dates, times_of_day)):
        #             x_index = np.where(unique_dates == date)[0][0]
        #             y_index = time.hour * 60 + time.minute
                    
        #             if rotor_shadow[i, idx] and tower_shadow[i, idx]:
        #                 shadow_2d[y_index, x_index] = 3
        #             elif rotor_shadow[i, idx]:
        #                 shadow_2d[y_index, x_index] = 1
        #             elif tower_shadow[i, idx]:
        #                 shadow_2d[y_index, x_index] = 2

        #         base_rgba = to_rgba(base_colors[i % len(base_colors)])
        #         cmap = ListedColormap([
        #             (0, 0, 0, 0),
        #             (*base_rgba[:3], 0.2),
        #             (*base_rgba[:3], 0.55),
        #             (*base_rgba[:3], 1.0)
        #         ])

        #         x = mdates.date2num(pd.to_datetime(unique_dates))
        #         y = np.arange(1440)
        #         X, Y = np.meshgrid(x, y)
        #         ax.pcolormesh(X, Y, shadow_2d, cmap=cmap, shading='nearest', vmin=0, vmax=3)

        #         legend_patches.extend([
        #             mpatches.Patch(color=(*base_rgba[:3], 1.0), label=f'Point {i+1} Both'),
        #             mpatches.Patch(color=(*base_rgba[:3], 0.55), label=f'Point {i+1} Tower'),
        #             mpatches.Patch(color=(*base_rgba[:3], 0.2), label=f'Point {i+1} Rotor')
        #         ])

        #     ax.legend(handles=legend_patches, 
        #             loc='lower center', 
        #             bbox_to_anchor=(0.5, -0.3), 
        #             ncol=len(legend_patches)//3)

        #     ax.xaxis_date()
            
        #     # Dynamic x-axis tick formatting based on time range
        #     date_range = (pd.to_datetime(unique_dates[-1]) - pd.to_datetime(unique_dates[0])).days
            
        #     if date_range <= 7:  # Less than a week
        #         ax.xaxis.set_major_locator(mdates.DayLocator())
        #         ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
        #         ax.xaxis.set_minor_locator(mdates.HourLocator(interval=6))
        #     elif date_range <= 60:  # Less than two months
        #         ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
        #         ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
        #         ax.xaxis.set_minor_locator(mdates.DayLocator(interval=1))
        #     elif date_range <= 365:  # Less than a year
        #         ax.xaxis.set_major_locator(mdates.MonthLocator())
        #         ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        #         ax.xaxis.set_minor_locator(mdates.DayLocator(interval=7))
        #     else:  # More than a year
        #         ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        #         ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        #         ax.xaxis.set_minor_locator(mdates.MonthLocator())
            
        #     plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

        #     ax.set_ylim(0, 1440)
        #     ax.set_yticks(np.arange(0, 1440, 120))
        #     ax.set_yticklabels([f'{h:02d}:00' for h in range(0, 24, 2)])

        #     ax.set_xlabel('Date')
        #     ax.set_ylabel('Time of Day')
        #     ax.set_title('Shadow Map Visualization')
        #     plt.tight_layout()
        #     plt.grid(True, linestyle=':', alpha=0.7)

        #     fig.patch.set_alpha(0)
        #     ax.patch.set_alpha(0)
        #     plt.show()
            
        #     return fig, ax


    def __call__(self, rec_x, rec_y, rec_h, rec_crs, mode : str = "both"):
        rec_x = np.atleast_1d(rec_x)
        rec_y = np.atleast_1d(rec_y)
        rec_h = np.ones_like(rec_x)*rec_h
        rec_z = self.elevation_function(rec_x, rec_y) + rec_h
        rec_converter = CoordinateConverter(rec_x, rec_y, rec_crs)

        longitude, latitude = self.src_converter.to_wgs84()
        sun_vectors, _ = solar_position(self.time, latitude, longitude)
        
        rec_x, rec_y, _ = rec_converter.to_utm()
        
        rotor_shadow, tower_shadow = self.shadow_tracing(rec_x, rec_y, rec_z, self.wind_direction_vector, sun_vectors, mode)
        return rotor_shadow, tower_shadow
        
    
if __name__ == "__main__":
    import os
    import sys

    import numpy as np
    import xarray as xr

    from py_wake.examples.data import example_data_path
    from py_wake.flow_map import XYGrid
    from py_wake.literature.gaussian_models import Bastankhah_PorteAgel_2014
    from py_wake.site import XRSite
    from py_wake.wind_turbines import WindTurbine
    from py_wake.wind_turbines.power_ct_functions import CubePowerSimpleCt

    # CUR_DIR = os.path.dirname(os.path.abspath(__file__))
    # PROJ_DIR = os.path.dirname(os.path.dirname(CUR_DIR))
    # sys.path.append(PROJ_DIR)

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
    print(time_stamp.shape, ws.shape, wd.shape)
    src_crs = "EPSG:4326"
    sm = sim_res_time.shadow_model(src_crs)
    
    rec_crs = "EPSG:4326"
    mode = "both"

    xx = np.linspace(11.99, 12.03, 50)
    yy = np.linspace(54.99, 55.03, 50)
    rec_x, rec_y = np.meshgrid(xx, yy)
    
    # shadow_map = sm.shadow_map(rec_crs, mode, grid=XYGrid(x=np.linspace(11.99, 12.03, 50), y=np.linspace(54.99, 55.03, 50), h=0))
    # print(shadow_map)
    from matplotlib.colors import LogNorm
    sm.plot_shadow(rec_crs, mode, grid=XYGrid(x=np.linspace(11.99, 12.03, 50), y=np.linspace(54.99, 55.03,50), h=0), norm=LogNorm())
    
    # sm.animate_shadow(rec_crs, mode, 
    #                 grid=XYGrid(x=np.linspace(11.99, 12.03, 50), 
    #                            y=np.linspace(54.99, 55.03, 50), 
    #                            h=0))
    
    # rec_x, rec_y = [12.0255, 12.025, 12.015], [55.023, 55.024, 55.005]
    # sm.shadow_calendar(rec_x, rec_y, mode=mode)